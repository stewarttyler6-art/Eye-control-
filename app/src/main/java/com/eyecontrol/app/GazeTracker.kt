package com.eyecontrol.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import kotlin.math.hypot

data class GazeEvent(
    val normX: Float,
    val normY: Float,
    val isBlinking: Boolean,
    val shouldTap: Boolean
)

class GazeTracker(
    context: Context,
    private val onGaze: (GazeEvent) -> Unit
) {
    private val filterX = OneEuroFilter(minCutoff = 1.1f, beta = 0.04f)
    private val filterY = OneEuroFilter(minCutoff = 1.1f, beta = 0.04f)

    private var blinkStartMs: Long? = null
    private var tapFiredForCurrentBlink = false

    private val blinkEarThreshold = 0.18f
    private val holdBlinkTapMs = 450L

    private var landmarker: FaceLandmarker? = null

    init {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("face_landmarker.task")
            .build()

        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(1)
            .setResultListener { result, _ ->
                if (result.faceLandmarks().isEmpty()) return@setResultListener
                val lm = result.faceLandmarks()[0]
                if (lm.size < 474) return@setResultListener

                val irisX = (lm[468].x() + lm[473].x()) * 0.5f
                val irisY = (lm[468].y() + lm[473].y()) * 0.5f

                val rawNormX = ((1f - irisX) - 0.5f) * 2.4f + 0.5f
                val rawNormY = (irisY - 0.5f) * 2.8f + 0.5f

                val now = SystemClock.uptimeMillis()
                val smoothX = filterX.filter(rawNormX.coerceIn(0f, 1f), now)
                val smoothY = filterY.filter(rawNormY.coerceIn(0f, 1f), now)

                val earLeft = computeEar(lm, 33, 160, 158, 133, 153, 144)
                val earRight = computeEar(lm, 362, 385, 387, 263, 373, 380)
                val avgEar = (earLeft + earRight) * 0.5f

                val isBlinking = avgEar < blinkEarThreshold
                var shouldTap = false

                if (isBlinking) {
                    val start = blinkStartMs ?: now.also { blinkStartMs = it }
                    if (!tapFiredForCurrentBlink && (now - start) >= holdBlinkTapMs) {
                        shouldTap = true
                        tapFiredForCurrentBlink = true
                    }
                } else {
                    blinkStartMs = null
                    tapFiredForCurrentBlink = false
                }

                onGaze(GazeEvent(smoothX, smoothY, isBlinking, shouldTap))
            }
            .build()

        landmarker = FaceLandmarker.createFromOptions(context, options)
    }

    fun processFrame(imageProxy: ImageProxy) {
        val currentLandmarker = landmarker ?: run {
            imageProxy.close()
            return
        }

        val bitmap = imageProxy.toBitmap()
        val matrix = Matrix().apply {
            postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
        }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        val mpImage = BitmapImageBuilder(rotated).build()
        currentLandmarker.detectAsync(mpImage, SystemClock.uptimeMillis())
        imageProxy.close()
    }

    fun close() {
        landmarker?.close()
        landmarker = null
    }

    private fun computeEar(
        lm: List<NormalizedLandmark>,
        p1: Int, p2: Int, p3: Int, p4: Int, p5: Int, p6: Int
    ): Float {
        val v1 = dist(lm[p2], lm[p6])
        val v2 = dist(lm[p3], lm[p5])
        val h = dist(lm[p1], lm[p4]).coerceAtLeast(1e-5f)
        return (v1 + v2) / (2f * h)
    }

    private fun dist(a: NormalizedLandmark, b: NormalizedLandmark): Float {
        return hypot(a.x() - b.x(), a.y() - b.y())
    }
}
