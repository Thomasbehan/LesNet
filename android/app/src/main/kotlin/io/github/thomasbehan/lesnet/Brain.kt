package io.github.thomasbehan.lesnet

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.os.Build
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.util.EnumSet
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Runs the network on whichever part of this phone does it best.
 *
 * It starts on the processor, which always works. Once, when the phone is idle, it tries the phone's AI chip (NPU) through
 * Android's neural networks interface and keeps it only if it gives the same answers and is clearly faster.
 * A faulty chip driver can take the whole app down, so the choice is written down as "processor" before trying: after
 * a crash the app simply opens on the processor and never tries that chip again.
 */
class Brain(private val context: Context) {
    private val env = OrtEnvironment.getEnvironment()
    private val notes = context.getSharedPreferences("brain", Context.MODE_PRIVATE)
    private val phone = "${Build.FINGERPRINT}/${BuildVersion.of(context)}"
    private val home = unpack()
    private var session: OrtSession

    var chip: String
        private set

    init {
        if (notes.getString("phone", null) != phone) notes.edit().clear().putString("phone", phone).commit()
        chip = if (notes.getString("chip", null) == NPU) NPU else PROCESSOR
        session = try {
            open(chip)
        } catch (e: Exception) {
            settle(PROCESSOR)
            chip = PROCESSOR
            open(PROCESSOR)
        }
    }

    fun read(x: FloatArray): Reading = run(session, x)

    /** Worth calling once, after the first screen is ready. Returns what it found, in words, for the log. */
    fun tryFaster(): String {
        if (notes.contains("chip") || Build.VERSION.SDK_INT < 29) return "already settled on $chip"
        settle(PROCESSOR)
        val x = probe()
        val want = run(session, x)
        val slow = time(session, x)
        session.close()                                                 // one at a time: two copies would crowd a small phone
        try {
            session = open(NPU)
            val same = likeness(want, run(session, x))
            val fast = time(session, x)
            Log.i(TAG, "processor $slow ms, AI chip $fast ms, likeness $same")
            if (same >= 0.9995 && fast < slow * 0.8) {
                chip = NPU
                settle(NPU)
                return "switched to the AI chip"
            }
            session.close()
        } catch (e: Exception) {
            Log.i(TAG, "the AI chip can't run this model", e)
        }
        session = open(PROCESSOR)
        return "kept the processor"
    }

    private fun settle(which: String) { notes.edit().putString("chip", which).commit() }

    private fun open(which: String): OrtSession = OrtSession.SessionOptions().use { o ->
        o.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
        o.setInterOpNumThreads(1)
        if (which == NPU) o.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED))
        env.createSession(File(home, if (which == NPU) "model-npu.onnx" else "model.onnx").path, o)
    }

    private fun run(s: OrtSession, x: FloatArray): Reading {
        val side = Checker.SIDE.toLong()
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, side, side)).use { t -> s.run(mapOf("image" to t)).use(::reading) }
    }

    private fun time(s: OrtSession, x: FloatArray) = List(5) { val t = System.nanoTime(); run(s, x); (System.nanoTime() - t) / 1_000_000 }.sorted()[2]

    /** The app carries the weights at half size; they are written out once at the size the processor wants. */
    private fun unpack(): File {
        val home = File(context.filesDir, "model-${BuildVersion.of(context)}")
        val done = File(home, "model.onnx")
        if (done.exists()) return home
        context.filesDir.listFiles { f -> f.name.startsWith("model-") }?.forEach { it.deleteRecursively() }
        home.mkdirs()
        val half = context.assets.open("model/weights.bin").use { it.readBytes() }
        val whole = context.assets.open("model/whole.bin").use { it.readBytes() }
        RandomAccessFile(File(home, "model.onnx.data"), "rw").use { f ->
            f.setLength(half.size * 2L)
            val to = f.channel.map(FileChannel.MapMode.READ_WRITE, 0, half.size * 2L)
            Weights.unpack(half, whole, to)
            to.force()
        }
        val part = File(home, "model.part")
        for ((name, to) in listOf("model-npu.onnx" to File(home, "model-npu.onnx"), "model.onnx" to part))
            context.assets.open("model/$name").use { i -> to.outputStream().use { i.copyTo(it) } }
        check(part.renameTo(done)) { "could not finish unpacking" }     // last, so a half-written model is never opened
        return home
    }

    companion object {
        const val PROCESSOR = "processor"
        const val NPU = "AI chip"
        const val TAG = "LesNet"

        fun reading(r: OrtSession.Result): Reading {
            fun part(name: String) = (r.get(name).get() as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also(b::get) }
            return Reading(part("say"), part("where"), part("feat"))
        }

        /** A made-up picture with detail at several sizes: enough to show up a chip that rounds too coarsely. */
        fun probe() = FloatArray(3 * Checker.SIDE * Checker.SIDE) { i ->
            val c = i / (Checker.SIDE * Checker.SIDE)
            val y = i / Checker.SIDE % Checker.SIDE
            val x = i % Checker.SIDE
            (0.62f - 0.09f * c + 0.1f * sin(x / (9f + c)) * sin(y / 13f) + 0.05f * sin(x * 1.7f + y * 0.9f)).coerceIn(0f, 1f)
        }

        /** 1 when two readings point the same way in every part. */
        fun likeness(a: Reading, b: Reading) = minOf(likeness(a.say, b.say), likeness(a.where, b.where), likeness(a.feat, b.feat))

        private fun likeness(a: FloatArray, b: FloatArray): Double {
            var ab = 0.0
            var aa = 0.0
            var bb = 0.0
            for (i in a.indices) { ab += a[i] * b[i].toDouble(); aa += a[i] * a[i].toDouble(); bb += b[i] * b[i].toDouble() }
            return ab / sqrt(aa * bb)
        }
    }
}

private object BuildVersion {
    fun of(context: Context): Long = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
}
