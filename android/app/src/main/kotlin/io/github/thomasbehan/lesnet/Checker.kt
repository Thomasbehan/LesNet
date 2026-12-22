package io.github.thomasbehan.lesnet

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt

/** What the network gives back: [say], 7 numbers for each patch; [where], 2 for each patch; [feat], 384 for the photo. */
class Reading(val say: FloatArray, val where: FloatArray, val feat: FloatArray)

/**
 * Checks one photo of a spot. The same steps, in the same order, as lesnet/spot.py on the website; CheckerTest holds the
 * two to the same answers. [read] runs the network on 3 x 256 x 256 numbers.
 */
class Checker(private val heads: JSONObject, private val read: (FloatArray) -> Reading) {
    private val gate = heads.getJSONObject("gate")
    private val gateNames = gate.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
    private val gateW = gate.getJSONArray("w").let { a -> List(a.length()) { numbers(a.getJSONArray(it)) } }
    private val gateB = numbers(gate.getJSONArray("b"))
    private val centre = numbers(heads.getJSONArray("mu"))
    private val genCut = heads.getJSONObject("gen").getDouble("check")
    private val melCut = heads.getJSONObject("mel").getDouble("check")

    /** The cut-offs that belong to this model, for the screens. */
    val rules: JSONObject = JSONObject().apply { for (k in listOf("version", "gen", "mel", "dx", "same", "screen")) put(k, heads.get(k)) }

    fun check(photo: ByteArray): JSONObject {
        require(photo.size == SIDE * SIDE * 3) { "expected ${SIDE * SIDE * 3} bytes of pixels" }
        val started = System.nanoTime()
        val r = read(prepare(photo))
        val parts = Array(PATCHES) { p -> DoubleArray(NAMES) { r.where[p * 2].toDouble() * r.say[p * NAMES + it] } }
        val y = DoubleArray(NAMES) { k -> parts.sumOf { it[k] } }

        val (gen, genPull) = weigh(y) { it < CANCERS }
        val (mel, melPull) = weigh(y) { it == MELANOMA }
        val pull = if (mel - melCut > gen - genCut) melPull else genPull
        val z = List(gateB.size) { k -> gateB[k] + r.feat.indices.sumOf { gateW[k][it] * r.feat[it] } }
        val share = z.map { exp(it - z.max()) }.let { e -> val t = e.sum(); e.map { it / t } }
        val spot = share[gateNames.indexOf("spot")]
        val what = if (spot >= gate.getDouble("t")) "spot" else gateNames.indices.filter { gateNames[it] != "spot" }.maxBy { share[it] }.let { gateNames[it] }
        val own = DoubleArray(centre.size) { r.feat[it] - centre[it] }
        val size = sqrt(own.sumOf { it * it })
        return JSONObject()
            .put("gen", gen).put("mel", mel).put("dx", list(y.map { round(it, 4) }))
            .put("kind", what).put("spot", round(spot, 4))
            .put("focus", list(parts.map { p -> round(PATCHES * p.indices.sumOf { p[it] * pull[it] }, 3) }))
            .put("id", list(own.map { round(it / size, 4) })).put("ms", (System.nanoTime() - started) / 1_000_000)
    }

    /** Log-odds of one group of conditions against the rest, and the pull of every condition on it. */
    private fun weigh(y: DoubleArray, inGroup: (Int) -> Boolean): Pair<Double, DoubleArray> {
        val pull = DoubleArray(y.size)
        var odds = 0.0
        for ((side, sign) in listOf(y.indices.filter(inGroup) to 1, y.indices.filterNot(inGroup) to -1)) {
            val top = side.maxOf { y[it] }
            val sum = side.sumOf { exp(y[it] - top) }
            odds += sign * (top + ln(sum))
            for (k in side) pull[k] = sign * exp(y[k] - top) / sum
        }
        return odds to pull
    }

    companion object {
        const val SIDE = 256
        const val PATCHES = 256
        const val NAMES = 7
        const val DIM = 384
        private const val CANCERS = 4                                   // conditions 0-3 are cancers or can become one
        private const val MELANOMA = 2

        private fun numbers(a: JSONArray) = DoubleArray(a.length()) { a.getDouble(it) }
        private fun list(a: List<Double>) = JSONArray().apply { a.forEach { put(it) } }
        private fun round(v: Double, places: Int) = 10.0.pow(places).let { Math.rint(v * it) / it }

        /** Red, green and blue bytes side by side, to one whole picture per colour, 0 to 1. */
        fun prepare(photo: ByteArray) = FloatArray(photo.size) { i ->
            (photo[i % (SIDE * SIDE) * 3 + i / (SIDE * SIDE)].toInt() and 255) / 255f
        }
    }
}
