package io.github.thomasbehan.lesnet

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import java.nio.file.Files

/** The phone and the website must say the same about the same photo. */
class CheckerTest {
    private val model = File("src/main/assets/model")
    private val samples = File("src/test/resources/samples")
    private val env = OrtEnvironment.getEnvironment()

    private fun encoder(name: String): OrtSession {
        val home = Files.createTempDirectory("lesnet").toFile().apply { deleteOnExit() }
        val half = File(model, "weights.bin").readBytes()
        val wide = ByteBuffer.allocate(half.size * 2)
        Weights.unpack(half, File(model, "whole.bin").readBytes(), wide)
        File(home, "encoder_fp32.onnx.data").apply { deleteOnExit() }.writeBytes(wide.array())
        val graph = File(home, "encoder.onnx").apply { deleteOnExit() }
        File(model, name).copyTo(graph)
        return OrtSession.SessionOptions().use { it.setIntraOpNumThreads(2); env.createSession(graph.path, it) }
    }

    private fun list(a: JSONArray) = List(a.length()) { a.getDouble(it) }

    @Test
    fun answersMatchTheWebsite() = compare("encoder.onnx")

    @Test
    fun answersMatchInTheStepsForAiChips() = compare("encoder-npu.onnx")

    private fun compare(name: String) {
        val want = JSONObject(File(samples, "answers.json").readText())
        encoder(name).use { session ->
            val checker = Checker(JSONObject(File(model, "heads.json").readText())) { x ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, 224, 224)).use { t ->
                    session.run(mapOf("image" to t)).use { r -> FloatArray(256 * 384).also { (r[0] as OnnxTensor).floatBuffer.get(it) } }
                }
            }
            assertTrue(want.length() >= 8)
            for (photo in want.keys()) {
                val w = want.getJSONObject(photo)
                val g = checker.check(File(samples, "$photo.rgb").readBytes())
                println("$name $photo  website ${w.getDouble("gen")} ${w.getDouble("mel")}  phone ${g.getDouble("gen")} ${g.getDouble("mel")}")
                assertEquals(photo, w.getString("kind"), g.getString("kind"))
                for (k in listOf("gen", "mel", "spot")) assertEquals("$photo $k", w.getDouble(k), g.getDouble(k), 0.015)
                for (k in listOf("dx", "id", "focus")) list(w.getJSONArray(k)).zip(list(g.getJSONArray(k))).forEach { (a, b) -> assertEquals("$photo $k", a, b, 0.1) }
                assertEquals(w.getJSONArray("focus").length(), g.getJSONArray("focus").length())
            }
            assertEquals(setOf("gen", "mel", "dx", "same", "screen"), checker.rules.keys().asSequence().toSet())
        }
    }

    @Test
    fun halvesWidenExactly() {
        val halves = shortArrayOf(0, 0x3c00, 0xc000.toShort(), 0x3555, 1, 0x7bff, 0x8000.toShort(), 0x7c00)
        val out = FloatBuffer.allocate(halves.size)
        Weights.widen(ShortBuffer.wrap(halves), out)
        val want = floatArrayOf(0f, 1f, -2f, 0.33325195f, 5.9604645e-8f, 65504f, -0f, Float.POSITIVE_INFINITY)
        for (i in want.indices) assertEquals(want[i], out.get(i), 0f)
    }

    @Test
    fun aWrongSizedPhotoIsRefused() {
        val checker = Checker(JSONObject(File(model, "heads.json").readText())) { error("must not be reached") }
        val refused = try { checker.check(ByteArray(10)); false } catch (_: IllegalArgumentException) { true }
        assertTrue(refused)
    }
}
