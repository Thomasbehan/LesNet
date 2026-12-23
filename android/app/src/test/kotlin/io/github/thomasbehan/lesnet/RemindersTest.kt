package io.github.thomasbehan.lesnet

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RemindersTest {
    private val dates = listOf(500L, 100L, 300L, 300L)

    @Test fun wakesForTheNextDateOnly() {
        assertEquals(100L, Reminders.next(dates, 0))
        assertEquals(500L, Reminders.next(dates, 300))
        assertNull(Reminders.next(dates, 500))
        assertNull(Reminders.next(emptyList(), 0))
    }

    @Test fun countsWhatCameDueSinceTheLastNotice() {
        assertEquals(1, Reminders.due(dates, told = 0, now = 200))
        assertEquals(2, Reminders.due(dates, told = 200, now = 420))       // woken late: both of that day's spots
        assertEquals(0, Reminders.due(dates, told = 300, now = 499))
    }
}
