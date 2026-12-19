package com.eyecontrol.app

import kotlin.math.PI
import kotlin.math.abs

class OneEuroFilter(
    private val minCutoff: Float = 1.0f,
    private val beta: Float = 0.04f,
    private val dCutoff: Float = 1.0f
) {
    private var prevX: Float? = null
    private var prevDx: Float = 0f
    private var prevTimeMs: Long? = null

    fun filter(x: Float, timestampMs: Long): Float {
        val lastT = prevTimeMs
        val lastX = prevX
        if (lastT == null || lastX == null) {
            prevX = x
            prevDx = 0f
            prevTimeMs = timestampMs
            return x
        }

        val dt = ((timestampMs - lastT).coerceAtLeast(1L)) / 1000f
        val aD = smoothingFactor(dt, dCutoff)
        val dx = (x - lastX) / dt
        val dxHat = exponentialSmoothing(aD, dx, prevDx)

        val cutoff = minCutoff + beta * abs(dxHat)
        val a = smoothingFactor(dt, cutoff)
        val xHat = exponentialSmoothing(a, x, lastX)

        prevX = xHat
        prevDx = dxHat
        prevTimeMs = timestampMs
        return xHat
    }

    private fun smoothingFactor(dt: Float, cutoff: Float): Float {
        val r = 2f * PI.toFloat() * cutoff * dt
        return r / (r + 1f)
    }

    private fun exponentialSmoothing(a: Float, x: Float, xPrev: Float): Float {
        return a * x + (1f - a) * xPrev
    }
}
