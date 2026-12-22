package io.github.thomasbehan.lesnet

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer

/** The model's weights as the app carries them (commands/build_phone_app.py), and back to the size the processor wants. */
object Weights {
    private val table by lazy { FloatArray(65536) { one(it) } }

    /** [half] holds every weight in two bytes. [whole] then replaces the scales and offsets, which must stay exact. */
    fun unpack(half: ByteArray, whole: ByteArray, out: ByteBuffer) {
        val to = out.order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        widen(ByteBuffer.wrap(half).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer(), to)
        val exact = ByteBuffer.wrap(whole).order(ByteOrder.LITTLE_ENDIAN)
        while (exact.hasRemaining()) {
            val at = exact.getInt()
            repeat(exact.getInt()) { to.put(at + it, exact.getFloat()) }
        }
    }

    fun widen(from: ShortBuffer, to: FloatBuffer) {
        val block = ShortArray(65536)
        val wide = FloatArray(65536)
        while (from.hasRemaining()) {
            val n = minOf(block.size, from.remaining())
            from.get(block, 0, n)
            for (i in 0 until n) wide[i] = table[block[i].toInt() and 0xffff]
            to.put(wide, 0, n)
        }
    }

    private fun one(h: Int): Float {
        val sign = h shl 16 and 0x80000000.toInt()
        val e = h shr 10 and 31
        val f = h and 1023
        return when (e) {
            0 -> f * 5.9604645e-8f * if (sign == 0) 1 else -1            // too small for the usual form
            31 -> Float.fromBits(sign or 0x7f800000 or (f shl 13))
            else -> Float.fromBits(sign or (e + 112 shl 23) or (f shl 13))
        }
    }
}
