package io.github.thomasbehan.lesnet

import android.Manifest
import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat

/**
 * Says when a tracked spot is due another look. The page sends the dates; the phone keeps them and wakes itself.
 *
 * A notice shows on a locked screen, so it never names the spot or the person. The page doesn't send the names here.
 */
object Reminders {
    private const val CHANNEL = "due"
    private const val NOTICE = 1

    /** The next date to wake for, or null. */
    fun next(times: List<Long>, now: Long): Long? = times.filter { it > now }.minOrNull()

    /** How many spots came due since the last notice. Phones may wake an app late, never early. */
    fun due(times: List<Long>, told: Long, now: Long): Int = times.count { it in (told + 1)..now }

    fun allowed(c: Context): Boolean = NotificationManagerCompat.from(c).areNotificationsEnabled() &&
        (Build.VERSION.SDK_INT < 33 || c.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED)

    private fun kept(c: Context) = c.getSharedPreferences("reminders", Context.MODE_PRIVATE)
    fun asked(c: Context) = kept(c).getBoolean("asked", false)
    fun asking(c: Context) = kept(c).edit().putBoolean("asked", true).apply()
    private fun times(c: Context) = kept(c).getString("times", "").orEmpty().split(',').mapNotNull { it.toLongOrNull() }

    /** Replaces every date. Those already past need no notice: the person has just been looking at the list. */
    fun plan(c: Context, times: List<Long>) {
        kept(c).edit().putString("times", times.joinToString(",")).putLong("told", System.currentTimeMillis()).apply()
        NotificationManagerCompat.from(c).cancel(NOTICE)
        wake(c)
    }

    private fun wake(c: Context) {
        val alarm = c.getSystemService(AlarmManager::class.java)
        val call = PendingIntent.getBroadcast(c, 0, Intent(c, Bell::class.java), PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        val at = next(times(c), System.currentTimeMillis())
        if (at == null) alarm.cancel(call) else alarm.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, call)      // to the hour is near enough, and needs no permission
    }

    fun ring(c: Context) {
        val now = System.currentTimeMillis()
        val n = due(times(c), kept(c).getLong("told", now), now)
        if (n > 0 && allowed(c)) {
            kept(c).edit().putLong("told", now).apply()
            show(c, n)
        }
        wake(c)
    }

    @Suppress("MissingPermission")                                       // allowed() has just been asked
    private fun show(c: Context, n: Int) {
        val manager = NotificationManagerCompat.from(c)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, c.getString(R.string.reminders), NotificationManager.IMPORTANCE_DEFAULT))
        val open = PendingIntent.getActivity(c, 0, Intent(c, MainActivity::class.java), PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        manager.notify(NOTICE, NotificationCompat.Builder(c, CHANNEL)
            .setSmallIcon(R.drawable.notice)
            .setColor(0xFF0C3C6C.toInt())
            .setContentTitle(c.resources.getQuantityString(R.plurals.due, n, n))
            .setContentText(c.getString(R.string.compare))
            .setVisibility(NotificationCompat.VISIBILITY_PRIVATE)
            .setContentIntent(open)
            .setAutoCancel(true)
            .build())
    }
}

/** Woken on a due date, and after a restart or an update, when Android forgets every alarm. */
class Bell : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) = Reminders.ring(context)
}
