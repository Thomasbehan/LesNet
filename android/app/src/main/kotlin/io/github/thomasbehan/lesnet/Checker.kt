package io.github.thomasbehan.lesnet

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Checks one photo of a spot. The same steps, in the same order, as lesnet/spot.py on the website; CheckerTest holds the
 * two to the same answers. [encode] turns 3 x 224 x 224 numbers into 256 patches of 384.
 */
class Checker(private val heads: JSONObject, private val encode: (FloatArray) -> FloatArray) {
    private class Line(val w: Array<DoubleArray>, val b: DoubleArray) {
        operator fun invoke(x: DoubleArray) = DoubleArray(b.size) { k -> b[k] + w[k].indices.sumOf { w[k][it] * x[it] } }
    }

    private val gen = line("gen")
    private val mel = line("mel")
    private val dx = line("dx")
    private val gate = line("gate")
    private val gateNames = heads.getJSONObject("gate").getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
    private val gateCut = heads.getJSONObject("gate").getDouble("t")
    private val centre = numbers(heads.getJSONArray("mu"))
    private val genCut = heads.getJSONObject("gen").getDouble("check")
    private val melCut = heads.getJSONObject("mel").getDouble("check")

    /** The cut-offs that belong to this model, for the screens. */
    val rules: JSONObject = JSONObject()
        .put("gen", cuts("gen")).put("mel", cuts("mel"))
        .put("dx", JSONObject().put("classes", heads.getJSONObject("dx").getJSONArray("classes")))
        .put("same", heads.getDouble("same")).put("screen", heads.getDouble("screen"))

    fun check(photo: ByteArray): JSONObject {
        require(photo.size == SIDE * SIDE * 3) { "expected ${SIDE * SIDE * 3} bytes of pixels" }
        val started = System.nanoTime()
        val tokens = encode(prepare(photo))
        val mean = DoubleArray(DIM)
        for (p in 0 until PATCHES) for (i in 0 until DIM) mean[i] += tokens[p * DIM + i].toDouble()
        for (i in 0 until DIM) mean[i] /= PATCHES.toDouble()

        val g = gen(mean)[0]
        val m = mel(mean)[0]
        val lead = if (m - melCut > g - genCut) mel else gen
        val z = gate(mean)
        val top = z.max()
        val share = z.map { exp(it - top) }.let { e -> val t = e.sum(); e.map { it / t } }
        val spot = share[gateNames.indexOf("spot")]
        val what = if (spot >= gateCut) "spot" else gateNames.indices.filter { gateNames[it] != "spot" }.maxBy { share[it] }.let { gateNames[it] }
        val own = DoubleArray(DIM) { mean[it] - centre[it] }
        val size = sqrt(own.sumOf { it * it })
        val focus = JSONArray()
        for (p in 0 until PATCHES) focus.put(round(lead.b[0] + (0 until DIM).sumOf { lead.w[0][it] * tokens[p * DIM + it] }, 3))
        return JSONObject()
            .put("gen", g).put("mel", m).put("dx", JSONArray(dx(mean).map { round(it, 4) }))
            .put("kind", what).put("spot", round(spot, 4)).put("focus", focus)
            .put("id", JSONArray(own.map { round(it / size, 4) })).put("ms", (System.nanoTime() - started) / 1_000_000)
    }

    private fun cuts(k: String) = heads.getJSONObject(k).let { JSONObject().put("check", it.getDouble("check")).put("soon", it.getDouble("soon")) }

    private fun line(k: String): Line {
        val h = heads.getJSONObject(k)
        val w = h.getJSONArray("w")
        return if (w.get(0) is JSONArray) Line(Array(w.length()) { numbers(w.getJSONArray(it)) }, numbers(h.getJSONArray("b")))
        else Line(arrayOf(numbers(w)), doubleArrayOf(h.getDouble("b")))
    }

    companion object {
        const val SIDE = 256
        const val VIEW = 224
        const val PATCHES = 256
        const val DIM = 384
        private const val WIDE = 258                                    // 1.15 times 224, as the encoder was fitted

        private fun numbers(a: JSONArray) = DoubleArray(a.length()) { a.getDouble(it) }
        private fun round(v: Double, places: Int) = 10.0.pow(places).let { Math.rint(v * it) / it }

        /** Pixels to the numbers the encoder expects: even out the light's colour, widen a touch, cut the middle. */
        fun prepare(photo: ByteArray): FloatArray {
            val a = widen(evenLight(photo))
            val off = (WIDE - VIEW) / 2
            val x = FloatArray(3 * VIEW * VIEW)
            for (y in 0 until VIEW) for (i in 0 until VIEW) for (c in 0 until 3)
                x[c * VIEW * VIEW + y * VIEW + i] = a[((y + off) * WIDE + i + off) * 3 + c] / 255f
            return x
        }

        /** "Shades of grey" colour constancy, power 6 (lesnet/ml/preprocessing.py). */
        private fun evenLight(photo: ByteArray): IntArray {
            val sixth = DoubleArray(256) { it.toDouble().pow(6) }
            val sum = DoubleArray(3)
            var brightest = 0
            for (i in photo.indices) {
                val v = photo[i].toInt() and 255
                if (v > brightest) brightest = v
                sum[i % 3] += sixth[v]
            }
            val m = DoubleArray(3) { (sum[it] / (photo.size / 3)).pow(1 / 6.0) }
            val norm = sqrt(m.sumOf { it * it }) + 1e-6
            val gain = DoubleArray(3) { m[it] / norm * sqrt(3.0) + 1e-6 }
            return IntArray(photo.size) { min(brightest.toDouble(), (photo[it].toInt() and 255) / gain[it % 3]).toInt() }
        }

        /** Pillow's bicubic resize from 256 to 258, one direction at a time, rounding in between as Pillow does. */
        private fun widen(src: IntArray): IntArray {
            val from = IntArray(WIDE)
            val weight = Array(WIDE) { i ->
                val c = (i + 0.5) * SIDE / WIDE
                val a = max(0, floor(c - 2 + 0.5).toInt())
                val b = min(SIDE, floor(c + 2 + 0.5).toInt())
                from[i] = a
                val w = DoubleArray(b - a) { cubic(a + it + 0.5 - c) }
                val t = w.sum()
                DoubleArray(w.size) { w[it] / t }
            }
            fun clip(v: Double) = floor(v + 0.5).toInt().coerceIn(0, 255)
            val mid = IntArray(WIDE * SIDE * 3)
            for (y in 0 until SIDE) for (x in 0 until WIDE) for (c in 0 until 3) {
                var v = 0.0
                for (j in weight[x].indices) v += weight[x][j] * src[(y * SIDE + from[x] + j) * 3 + c]
                mid[(y * WIDE + x) * 3 + c] = clip(v)
            }
            val out = IntArray(WIDE * WIDE * 3)
            for (y in 0 until WIDE) for (x in 0 until WIDE) for (c in 0 until 3) {
                var v = 0.0
                for (j in weight[y].indices) v += weight[y][j] * mid[((from[y] + j) * WIDE + x) * 3 + c]
                out[(y * WIDE + x) * 3 + c] = clip(v)
            }
            return out
        }

        private fun cubic(d: Double): Double {
            val x = abs(d)
            return if (x < 1) (1.5 * x - 2.5) * x * x + 1 else if (x < 2) ((-0.5 * x + 2.5) * x - 4) * x + 2 else 0.0
        }
    }
}
