package com.gctestimation.accelrecorder.gct

import android.content.Context
import android.util.Log
import org.json.JSONObject
import kotlin.math.max

/**
 * Pure-Kotlin 1D CNN inference engine for Ground Contact Time (GCT) prediction.
 *
 * ## Architecture (BatchNorm fused into Conv weights)
 * The CNN processes a 250×4 window (2 seconds at 125 Hz, 4 channels: ax, ay, az, mag)
 * through three convolutional blocks that progressively extract temporal features:
 *
 *   ```
 *   Input: (4 channels, 250 timepoints)
 *     → Conv1d(4→32, k=7, pad=3) → ReLU → MaxPool(2)   [250→125]
 *     → Conv1d(32→64, k=5, pad=2) → ReLU → MaxPool(2)   [125→62]
 *     → Conv1d(64→128, k=3, pad=1) → ReLU → MaxPool(2)  [62→31]
 *     → AdaptiveAvgPool(1)                                [31→1]
 *     → Linear(128→64) → ReLU
 *     → Linear(64→1)  → raw GCT prediction (ms)
 *   ```
 *
 * ## Why Pure Kotlin?
 * Running inference without TFLite/ONNX eliminates native library dependencies,
 * reduces APK size, and avoids version conflicts. The model is small enough
 * (~188KB weights) that pure Kotlin inference completes in < 1ms on modern phones.
 *
 * ## Post-Processing
 * 1. **Clamping** to [200, 600] ms — physiologically impossible GCT values
 *    outside this range are forced to the boundary
 * 2. **Moving average smoothing** over the last 5 predictions — reduces
 *    window-to-window jitter while retaining responsiveness
 *
 * ## GctResult Fields
 * - `rawGctMs`: The CNN's direct output (after clamping), from this single window
 * - `smoothedGctMs`: Moving average of the last N raw predictions; this is the
 *   value displayed prominently on the dashboard
 * - `latencyMs`: Wall-clock time for signal processing + inference (measured
 *   externally in GctPipeline, set via copy())
 *
 * Weights are loaded from `model_weights.json` in the assets folder.
 */
class GctModel(
    context: Context,
    modelFileName: String = "model_weights.json",
    private val gctMin: Float = 200f,
    private val gctMax: Float = 600f,
    private val smoothingWindow: Int = 5
) {
    // Conv layer params: weight[outCh][inCh][kernelSize], bias[outCh]
    private data class ConvLayer(
        val weight: Array<Array<FloatArray>>,  // [outCh][inCh][k]
        val bias: FloatArray,
        val padding: Int
    )

    // Linear layer params: weight[outFeatures][inFeatures], bias[outFeatures]
    private data class LinearLayer(
        val weight: Array<FloatArray>,
        val bias: FloatArray
    )

    private lateinit var conv1: ConvLayer
    private lateinit var conv2: ConvLayer
    private lateinit var conv3: ConvLayer
    private lateinit var fc1: LinearLayer
    private lateinit var fc2: LinearLayer

    private val recentPredictions = ArrayDeque<Float>(smoothingWindow + 1)

    companion object {
        private const val TAG = "GctModel"
    }

    init {
        // Load weights from JSON asset
        val json = context.assets.open(modelFileName).bufferedReader().use { it.readText() }
        val root = JSONObject(json)
        val layers = root.getJSONArray("layers")

        Log.i(TAG, "Loading model: ${root.getString("architecture")}, " +
                "params: ${root.getInt("total_params")}")

        for (i in 0 until layers.length()) {
            val layer = layers.getJSONObject(i)
            val name = layer.getString("name")
            val type = layer.getString("type")

            when (type) {
                "conv1d" -> {
                    val outCh = layer.getInt("out_channels")
                    val inCh = layer.getInt("in_channels")
                    val k = layer.getInt("kernel_size")
                    val pad = layer.getInt("padding")
                    val wFlat = layer.getJSONArray("weight")
                    val bArr = layer.getJSONArray("bias")

                    // Reshape flat weights to [outCh][inCh][k]
                    val weight = Array(outCh) { oc ->
                        Array(inCh) { ic ->
                            FloatArray(k) { ki ->
                                wFlat.getDouble(oc * inCh * k + ic * k + ki).toFloat()
                            }
                        }
                    }
                    val bias = FloatArray(outCh) { bArr.getDouble(it).toFloat() }

                    when (name) {
                        "conv1" -> conv1 = ConvLayer(weight, bias, pad)
                        "conv2" -> conv2 = ConvLayer(weight, bias, pad)
                        "conv3" -> conv3 = ConvLayer(weight, bias, pad)
                    }
                    Log.d(TAG, "  Loaded $name: Conv1d($inCh→$outCh, k=$k, pad=$pad)")
                }
                "linear" -> {
                    val outF = layer.getInt("out_features")
                    val inF = layer.getInt("in_features")
                    val wFlat = layer.getJSONArray("weight")
                    val bArr = layer.getJSONArray("bias")

                    val weight = Array(outF) { o ->
                        FloatArray(inF) { j ->
                            wFlat.getDouble(o * inF + j).toFloat()
                        }
                    }
                    val bias = FloatArray(outF) { bArr.getDouble(it).toFloat() }

                    when (name) {
                        "fc1" -> fc1 = LinearLayer(weight, bias)
                        "fc2" -> fc2 = LinearLayer(weight, bias)
                    }
                    Log.d(TAG, "  Loaded $name: Linear($inF→$outF)")
                }
                "adaptive_avg_pool1d" -> {
                    // No params to load
                }
            }
        }

        Log.i(TAG, "Model ready — pure Kotlin inference, no ML runtime needed")
    }

    /**
     * Run inference on a preprocessed window.
     *
     * @param windowData FloatArray of size 250*4 in row-major order
     *                   (output of SignalProcessor.processWindow)
     * @return GctResult with raw and smoothed GCT predictions
     */
    fun predict(windowData: FloatArray): GctResult {
        require(windowData.size == 250 * 4) {
            "Expected 250*4=1000 elements, got ${windowData.size}"
        }

        // Convert row-major (250, 4) to channels-first (4, 250)
        val channels = 4
        val length = 250
        val x = Array(channels) { c ->
            FloatArray(length) { t -> windowData[t * channels + c] }
        }

        // Block 1: Conv(4→32, k=7, pad=3) → ReLU → MaxPool(2)  [250→125]
        var feat = conv1dForward(x, conv1)
        reluInPlace(feat)
        feat = maxPool1d(feat, 2)

        // Block 2: Conv(32→64, k=5, pad=2) → ReLU → MaxPool(2)  [125→62]
        feat = conv1dForward(feat, conv2)
        reluInPlace(feat)
        feat = maxPool1d(feat, 2)

        // Block 3: Conv(64→128, k=3, pad=1) → ReLU → MaxPool(2)  [62→31]
        feat = conv1dForward(feat, conv3)
        reluInPlace(feat)
        feat = maxPool1d(feat, 2)

        // Global average pool → (128,)
        val pooled = FloatArray(feat.size) { c ->
            var sum = 0f
            for (j in feat[c].indices) sum += feat[c][j]
            sum / feat[c].size
        }

        // FC1(128→64) → ReLU
        var fc = linearForward(pooled, fc1)
        for (i in fc.indices) fc[i] = max(0f, fc[i])

        // FC2(64→1)
        val output = linearForward(fc, fc2)
        var rawGct = output[0]

        // Clamp to physiological range
        rawGct = rawGct.coerceIn(gctMin, gctMax)

        // Update smoothing buffer
        recentPredictions.addLast(rawGct)
        if (recentPredictions.size > smoothingWindow) {
            recentPredictions.removeFirst()
        }

        // Compute moving average
        val smoothedGct = recentPredictions.average().toFloat()

        return GctResult(
            rawGctMs = rawGct,
            smoothedGctMs = smoothedGct,
            windowCount = recentPredictions.size
        )
    }

    fun reset() {
        recentPredictions.clear()
    }

    fun close() {
        // No external resources to release
    }

    data class GctResult(
        val rawGctMs: Float,
        val smoothedGctMs: Float,
        val windowCount: Int,
        val latencyMs: Float = 0f      // End-to-end inference latency
    )

    // ─── Inference kernels ──────────────────────────────────────────

    /**
     * 1D convolution with same-padding.
     * input: [inCh][L], layer: weight[outCh][inCh][k], bias[outCh]
     * output: [outCh][L_out] where L_out = L (because of proper padding)
     */
    private fun conv1dForward(input: Array<FloatArray>, layer: ConvLayer): Array<FloatArray> {
        val outCh = layer.weight.size
        val inCh = layer.weight[0].size
        val k = layer.weight[0][0].size
        val pad = layer.padding
        val L = input[0].size
        val lOut = L  // same padding

        val output = Array(outCh) { FloatArray(lOut) }

        for (oc in 0 until outCh) {
            // Start with bias
            val bias = layer.bias[oc]
            for (j in 0 until lOut) {
                output[oc][j] = bias
            }

            for (ic in 0 until inCh) {
                val w = layer.weight[oc][ic]
                val inp = input[ic]
                for (j in 0 until lOut) {
                    var sum = 0f
                    for (ki in 0 until k) {
                        val idx = j - pad + ki
                        if (idx in 0 until L) {
                            sum += inp[idx] * w[ki]
                        }
                    }
                    output[oc][j] += sum
                }
            }
        }
        return output
    }

    /**
     * ReLU activation in-place.
     */
    private fun reluInPlace(data: Array<FloatArray>) {
        for (ch in data) {
            for (i in ch.indices) {
                if (ch[i] < 0f) ch[i] = 0f
            }
        }
    }

    /**
     * Max pooling with given kernel size and stride = kernel.
     */
    private fun maxPool1d(input: Array<FloatArray>, kernel: Int): Array<FloatArray> {
        val channels = input.size
        val lIn = input[0].size
        val lOut = lIn / kernel

        val output = Array(channels) { c ->
            FloatArray(lOut) { j ->
                var mx = Float.NEGATIVE_INFINITY
                for (ki in 0 until kernel) {
                    val v = input[c][j * kernel + ki]
                    if (v > mx) mx = v
                }
                mx
            }
        }
        return output
    }

    /**
     * Fully connected layer.
     * input: [inF], layer: weight[outF][inF], bias[outF]
     * output: [outF]
     */
    private fun linearForward(input: FloatArray, layer: LinearLayer): FloatArray {
        val outF = layer.weight.size
        val inF = layer.weight[0].size
        val output = FloatArray(outF)
        for (o in 0 until outF) {
            var sum = layer.bias[o]
            val w = layer.weight[o]
            for (j in 0 until inF) {
                sum += input[j] * w[j]
            }
            output[o] = sum
        }
        return output
    }
}
