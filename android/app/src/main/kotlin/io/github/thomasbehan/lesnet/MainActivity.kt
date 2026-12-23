package io.github.thomasbehan.lesnet

import android.Manifest
import android.annotation.SuppressLint
import android.app.KeyguardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.print.PrintAttributes
import android.print.PrintManager
import android.provider.Settings
import android.util.Base64
import android.util.Log
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.webkit.PermissionRequest
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.webkit.JavaScriptReplyProxy
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.IOException
import java.util.concurrent.Executors

/**
 * The website's screens, carried inside the app, with the phone itself in the place of the server.
 *
 * The page asks two things of a checker, /ready and /check (lesnet/spot.py). Here those questions go to [Checker] through
 * a message instead of over the internet, which this app has no permission to use.
 */
class MainActivity : ComponentActivity() {
    private lateinit var web: WebView
    private val desk = Executors.newSingleThreadExecutor()               // one photo at a time, never on the screen's thread
    private var edges = ""                                              // room to leave for the clock and the gesture bar
    private fun tellEdges() = web.evaluateJavascript("document.documentElement?.setAttribute('style', '$edges')", null)
    private var checker: Checker? = null

    private var camera: PermissionRequest? = null
    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { yes ->
        camera?.let { if (yes) it.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) else it.deny() }
        camera = null
    }

    private var remind: ((Boolean) -> Unit)? = null
    private val askNotices = registerForActivityResult(ActivityResultContracts.RequestPermission()) { remind?.invoke(Reminders.allowed(this)); remind = null }

    private var unlock: ((Boolean) -> Unit)? = null
    private val askUnlock = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { unlock?.invoke(it.resultCode == RESULT_OK); unlock = null }

    private var picked: ValueCallback<Array<Uri>>? = null
    private val pickPhotos = registerForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(4)) { give(it) }
    private val pickFile = registerForActivityResult(ActivityResultContracts.OpenDocument()) { give(listOfNotNull(it)) }
    private fun give(files: List<Uri>) { picked?.onReceiveValue(files.toTypedArray()); picked = null }

    private var saving: Pair<String, (Boolean) -> Unit>? = null
    private val saveFile = registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { to ->
        val (text, done) = saving ?: return@registerForActivityResult
        saving = null
        done(to != null && try { contentResolver.openOutputStream(to)!!.use { it.write(text.toByteArray()) }; true } catch (_: IOException) { false })
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(SystemBarStyle.dark(Color.TRANSPARENT), SystemBarStyle.auto(Color.TRANSPARENT, Color.TRANSPARENT))
        super.onCreate(savedInstanceState)
        web = WebView(this).apply { setBackgroundColor(Color.TRANSPARENT) }
        val frame = FrameLayout(this).apply { addView(web, MATCH_PARENT, MATCH_PARENT) }
        ViewCompat.setOnApplyWindowInsetsListener(frame) { v, all ->
            val bars = all.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            val keys = all.getInsets(WindowInsetsCompat.Type.ime()).bottom
            v.setPadding(bars.left, 0, bars.right, keys)
            val dot = resources.displayMetrics.density
            edges = "--top:${bars.top / dot}px;--bottom:${if (keys > 0) 0f else bars.bottom / dot}px"
            tellEdges()
            WindowInsetsCompat.CONSUMED
        }
        setContentView(frame)
        val engine = WebViewCompat.getCurrentWebViewPackage(this)?.versionName?.substringBefore('.')?.toIntOrNull() ?: 0
        if (engine < OLDEST || !WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) {
            setContentView(TextView(this).apply { setPadding(64, 160, 64, 64); textSize = 18f; text = getString(R.string.update_webview) })
            return
        }
        prepare()
        web.loadUrl(HOME)
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() = web.evaluateJavascript("window.lesnetBack ? lesnetBack() : false") { if (it != "true") finish() }
        })
    }

    @SuppressLint("SetJavaScriptEnabled")                                // every script is the app's own; nothing else can load
    private fun prepare() {
        web.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            mediaPlaybackRequiresUserGesture = false
            allowFileAccess = false
            allowContentAccess = false
            blockNetworkLoads = true
        }
        web.webViewClient = object : WebViewClient() {
            override fun onPageCommitVisible(view: WebView, url: String) = tellEdges()

            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse = file(request.url)

            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                if (request.url.host == HOST) return false
                if (request.url.scheme == "https") try { startActivity(Intent(Intent.ACTION_VIEW, request.url)) } catch (_: Exception) { }
                return true
            }
        }
        web.webChromeClient = object : WebChromeClient() {
            override fun onPermissionRequest(request: PermissionRequest) {
                if (request.origin.host != HOST || PermissionRequest.RESOURCE_VIDEO_CAPTURE !in request.resources) return request.deny()
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
                    return request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
                camera = request
                askCamera.launch(Manifest.permission.CAMERA)
            }

            override fun onShowFileChooser(view: WebView, back: ValueCallback<Array<Uri>>, wants: FileChooserParams): Boolean {
                picked?.onReceiveValue(null)
                picked = back
                if (wants.acceptTypes.any { it.startsWith("image") })
                    pickPhotos.launch(androidx.activity.result.PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                else pickFile.launch(arrayOf("application/json", "text/*", "application/octet-stream"))
                return true
            }
        }
        WebViewCompat.addWebMessageListener(web, "lesnetPhone", setOf("https://$HOST")) { _, message, _, mainFrame, reply ->
            if (mainFrame) answer(JSONObject(message.data ?: "{}"), reply)
        }
    }

    private fun answer(ask: JSONObject, reply: JavaScriptReplyProxy) {
        val id = ask.optInt("id")
        fun say(status: Int, body: Any?) = runOnUiThread {
            if (!isDestroyed) reply.postMessage(JSONObject().put("id", id).put("status", status).put("body", body).toString())
        }
        when (ask.optString("path")) {
            "/save" -> { saving = ask.getString("text") to { ok -> say(if (ok) 200 else 499, null) }; saveFile.launch(ask.getString("name")) }
            "/ready", "/check" -> desk.execute {
                try {
                    val c = checker ?: open()
                    if (ask.getString("path") == "/ready") say(200, c.rules)
                    else say(200, c.check(Base64.decode(ask.getString("photo"), Base64.DEFAULT)))
                } catch (e: Throwable) {                                 // the page explains and offers another try; the reason goes to the log
                    Log.e(Brain.TAG, "could not check", e)
                    say(if (e is IllegalArgumentException) 400 else 503, null)
                }
            }
            "/remind" -> runOnUiThread {                                 // every date at once, so nothing here can fall out of step with the page
                val times = ask.getJSONArray("times")
                Reminders.plan(this, List(times.length()) { times.getLong(it) })
                val tell = { on: Boolean -> say(200, JSONObject().put("on", on)) }
                val pressed = ask.optString("may") == "pressed"          // the Remind me button; "saved" is the one time it asks by itself
                val first = Build.VERSION.SDK_INT >= 33 && !Reminders.asked(this)
                when {
                    Reminders.allowed(this) || !(pressed || first && ask.optString("may") == "saved") -> tell(Reminders.allowed(this))
                    first || Build.VERSION.SDK_INT >= 33 && shouldShowRequestPermissionRationale(Manifest.permission.POST_NOTIFICATIONS) -> {
                        Reminders.asking(this)
                        remind = tell
                        askNotices.launch(Manifest.permission.POST_NOTIFICATIONS)
                    }
                    else -> {                                            // Android no longer lets the app ask, only the person can change it
                        tell(false)
                        startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, packageName))
                    }
                }
            }
            "/print" -> runOnUiThread {                                  // Android's own print screen, which can also save a PDF
                val name = ask.getString("name")
                getSystemService(PrintManager::class.java).print(name, web.createPrintDocumentAdapter(name), PrintAttributes.Builder().build())
                say(200, null)
            }
            "/unlock" -> runOnUiThread {                                 // the phone's own screen lock: fingerprint, face, pattern or PIN
                val tell = { ok: Any -> say(200, JSONObject().put("ok", ok)) }
                @Suppress("DEPRECATION")                                 // the newer way asks for one more permission and starts at Android 11
                val sheet = getSystemService(KeyguardManager::class.java).createConfirmDeviceCredentialIntent(getString(R.string.locked), null)
                if (sheet == null) tell(JSONObject.NULL) else { unlock = { ok -> tell(ok) }; askUnlock.launch(sheet) }
            }
            "/private" -> {                                              // no picture of the spots in the list of recent apps
                if (Build.VERSION.SDK_INT >= 33) runOnUiThread { setRecentsScreenshotEnabled(!ask.optBoolean("on")) }
                say(200, null)
            }
            "/bright" -> runOnUiThread {                                 // the front camera has no lamp: the screen lights the skin
                window.attributes = window.attributes.apply { screenBrightness = if (ask.optBoolean("on")) 1f else -1f }
                say(200, null)
            }
            else -> say(404, null)
        }
    }

    private fun open(): Checker {
        val b = Brain(applicationContext)
        val heads = JSONObject(assets.open("model/heads.json").use { it.readBytes().decodeToString() })
        web.postDelayed({
            if (!desk.isShutdown) desk.execute {
                try { Log.i(Brain.TAG, b.tryFaster()) } catch (e: Throwable) { Log.e(Brain.TAG, "starting afresh", e); checker = null }
            }
        }, 4000)
        return Checker(heads, b::read).also { checker = it }
    }

    /** Everything the page may load is in the app. Any other address gets an empty refusal. */
    private fun file(at: Uri): WebResourceResponse {
        val path = if (at.path == "/") "/index.html" else at.path.orEmpty()
        if (at.host == HOST && ".." !in path) try {
            val type = TYPES[path.substringAfterLast('.')] ?: "application/octet-stream"
            return WebResourceResponse(type, if (type.startsWith("image")) null else "utf-8", 200, "OK", mapOf("Cache-Control" to "no-cache"), assets.open("site$path"))
        } catch (_: IOException) { }
        return WebResourceResponse("text/plain", "utf-8", 404, "Not found", emptyMap(), ByteArrayInputStream(ByteArray(0)))
    }

    override fun onDestroy() {
        desk.shutdown()
        web.destroy()
        super.onDestroy()
    }

    private companion object {
        const val HOST = "appassets.androidplatform.net"                 // reserved by Android for files inside apps; it is never looked up
        const val HOME = "https://$HOST/"
        const val OLDEST = 123                                          // the first WebView that knows the screens' light and dark colours
        val TYPES = mapOf("html" to "text/html", "js" to "text/javascript", "css" to "text/css", "png" to "image/png", "jpg" to "image/jpeg", "json" to "application/json")
    }
}
