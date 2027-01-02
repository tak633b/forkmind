import Cocoa
import WebKit

final class ForkMindAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var statusItem: NSStatusItem!
    private var statusLineItem: NSMenuItem!
    private var modelLineItem: NSMenuItem!
    private var startStopItem: NSMenuItem!
    private var loginItem: NSMenuItem!

    private var serverProcess: Process?
    private var logHandle: FileHandle?
    private var intentionalStop = false
    private var healthTimer: Timer?

    private var webWindow: NSWindow?
    private var webView: WKWebView?

    private let loginPlistPath: String = {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return "\(home)/Library/LaunchAgents/com.forkmind.app.plist"
    }()

    private var configPath: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".forkmind/config.json")
    }

    private var logsDir: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".forkmind/logs")
    }

    private func currentPort() -> Int {
        guard let data = try? Data(contentsOf: configPath),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let p = obj["port"] as? Int, p >= 1024 && p <= 65535 else {
            return 18945
        }
        return p
    }

    private func baseURLString() -> String {
        return "http://127.0.0.1:\(currentPort())"
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        setupMenuBar()
        startServer()
        healthTimer = Timer.scheduledTimer(withTimeInterval: 4.0, repeats: true) { [weak self] _ in
            self?.refreshHealth()
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            self?.refreshHealth()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        intentionalStop = true
        stopServer()
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            if let img = NSImage(systemSymbolName: "brain.head.profile", accessibilityDescription: "ForkMind") {
                img.isTemplate = true
                btn.image = img
            } else {
                btn.title = "FM"
            }
            btn.toolTip = "ForkMind Local AI Server"
        }

        let menu = NSMenu()

        statusLineItem = NSMenuItem(title: "○ Starting ForkMind...", action: nil, keyEquivalent: "")
        statusLineItem.isEnabled = false
        menu.addItem(statusLineItem)

        modelLineItem = NSMenuItem(title: "   Model: -", action: nil, keyEquivalent: "")
        modelLineItem.isEnabled = false
        menu.addItem(modelLineItem)

        menu.addItem(NSMenuItem.separator())

        let chatItem = NSMenuItem(title: "Open Chat WebUI", action: #selector(openChatWindow), keyEquivalent: "c")
        chatItem.target = self
        menu.addItem(chatItem)

        let settingsItem = NSMenuItem(title: "Settings & Models...", action: #selector(openSettingsWindow), keyEquivalent: ",")
        settingsItem.target = self
        menu.addItem(settingsItem)

        let browserItem = NSMenuItem(title: "Open in Default Browser", action: #selector(openInBrowser), keyEquivalent: "b")
        browserItem.target = self
        menu.addItem(browserItem)

        menu.addItem(NSMenuItem.separator())

        startStopItem = NSMenuItem(title: "Stop Server", action: #selector(toggleServer), keyEquivalent: "")
        startStopItem.target = self
        menu.addItem(startStopItem)

        let restartItem = NSMenuItem(title: "Restart Server", action: #selector(restartServer), keyEquivalent: "r")
        restartItem.target = self
        menu.addItem(restartItem)

        menu.addItem(NSMenuItem.separator())

        loginItem = NSMenuItem(title: "Launch at Login", action: #selector(toggleLaunchAtLogin), keyEquivalent: "")
        loginItem.target = self
        loginItem.state = FileManager.default.fileExists(atPath: loginPlistPath) ? .on : .off
        menu.addItem(loginItem)

        let logsItem = NSMenuItem(title: "Open Logs Folder", action: #selector(openLogsFolder), keyEquivalent: "l")
        logsItem.target = self
        menu.addItem(logsItem)

        menu.addItem(NSMenuItem.separator())

        let quitItem = NSMenuItem(title: "Quit ForkMind", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    private func bundledForkMindDir() -> String {
        if let res = Bundle.main.resourcePath {
            let candidate = "\(res)/forkmind"
            if FileManager.default.fileExists(atPath: "\(candidate)/server.py") {
                return candidate
            }
        }
        return "\(FileManager.default.homeDirectoryForCurrentUser.path)/projects/forkmind"
    }

    private func resolvePythonCommand(forkmindDir: String) -> (executable: String, args: [String], env: [String: String]) {
        var env = ProcessInfo.processInfo.environment
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:\(home)/.local/bin"

        let omlxPy = "/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3.11"
        let omlxSite = "/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
        let omlxRes = "/Applications/oMLX.app/Contents/Resources"
        if fm.isExecutableFile(atPath: omlxPy) && fm.fileExists(atPath: omlxSite) {
            env["PYTHONPATH"] = "\(forkmindDir):\(omlxSite):\(omlxRes)"
            return (omlxPy, ["\(forkmindDir)/server.py", "--use-app-config"], env)
        }

        for uvPath in ["/opt/homebrew/bin/uv", "/usr/local/bin/uv", "\(home)/.local/bin/uv"] {
            if fm.isExecutableFile(atPath: uvPath) {
                env["PYTHONPATH"] = forkmindDir
                return (
                    uvPath,
                    ["run", "--no-project", "--quiet", "--python", "3.12", "--with", "numpy", "python3", "\(forkmindDir)/server.py", "--use-app-config"],
                    env
                )
            }
        }

        for py in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/usr/bin/python3"] {
            if fm.isExecutableFile(atPath: py) {
                env["PYTHONPATH"] = forkmindDir
                return (py, ["\(forkmindDir)/server.py", "--use-app-config"], env)
            }
        }
        return ("/usr/bin/python3", ["\(forkmindDir)/server.py", "--use-app-config"], env)
    }

    private func startServer() {
        if let proc = serverProcess, proc.isRunning {
            return
        }
        intentionalStop = false
        let forkmindDir = bundledForkMindDir()
        try? FileManager.default.createDirectory(at: logsDir, withIntermediateDirectories: true)
        let logFile = logsDir.appendingPathComponent("server.log")
        if !FileManager.default.fileExists(atPath: logFile.path) {
            FileManager.default.createFile(atPath: logFile.path, contents: nil)
        }
        logHandle = try? FileHandle(forWritingTo: logFile)
        logHandle?.seekToEndOfFile()

        let resolved = resolvePythonCommand(forkmindDir: forkmindDir)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: resolved.executable)
        proc.arguments = resolved.args
        proc.currentDirectoryURL = URL(fileURLWithPath: forkmindDir)
        proc.environment = resolved.env
        if let lh = logHandle {
            proc.standardOutput = lh
            proc.standardError = lh
        }

        proc.terminationHandler = { [weak self] p in
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.serverProcess = nil
                self.startStopItem.title = "Start Server"
                if !self.intentionalStop && p.terminationStatus == 42 {
                    self.statusLineItem.title = "↻ Restarting ForkMind..."
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
                        self.startServer()
                    }
                } else if !self.intentionalStop {
                    self.statusLineItem.title = "○ Stopped (exit \(p.terminationStatus))"
                } else {
                    self.statusLineItem.title = "○ Stopped"
                }
            }
        }

        do {
            try proc.run()
            serverProcess = proc
            startStopItem.title = "Stop Server"
            statusLineItem.title = "● Running (:\(currentPort()))"
        } catch {
            statusLineItem.title = "✕ Launch failed: \(error.localizedDescription)"
        }
    }

    private func stopServer() {
        intentionalStop = true
        if let proc = serverProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
        serverProcess = nil
        try? logHandle?.close()
        logHandle = nil
        statusLineItem.title = "○ Stopped"
        startStopItem.title = "Start Server"
    }

    private func refreshHealth() {
        guard let url = URL(string: "\(baseURLString())/health") else { return }
        var req = URLRequest(url: url, timeoutInterval: 2.0)
        req.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        URLSession.shared.dataTask(with: req) { [weak self] data, resp, _ in
            DispatchQueue.main.async {
                guard let self = self else { return }
                if let http = resp as? HTTPURLResponse, http.statusCode == 200,
                   let data = data,
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let model = (obj["served_model"] as? String) ?? (obj["backend_model"] as? String) ?? "unknown"
                    let em = obj["easymem"] as? [String: Any]
                    let turns = em?["turns"] as? Int ?? 0
                    self.statusLineItem.title = "● Running (:\(self.currentPort())) · Mem \(turns)"
                    self.modelLineItem.title = "   Model: \(model)"
                    self.startStopItem.title = "Stop Server"
                } else if self.serverProcess?.isRunning == true {
                    self.statusLineItem.title = "◐ Starting (:\(self.currentPort()))..."
                } else {
                    self.statusLineItem.title = "○ Stopped"
                    self.startStopItem.title = "Start Server"
                }
            }
        }.resume()
    }

    private func showWebWindow(path: String, title: String) {
        if webWindow == nil {
            let cfg = WKWebViewConfiguration()
            let wv = WKWebView(frame: NSRect(x: 0, y: 0, width: 1020, height: 760), configuration: cfg)
            wv.autoresizingMask = [.width, .height]
            let win = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 1020, height: 760),
                styleMask: [.titled, .closable, .miniaturizable, .resizable],
                backing: .buffered,
                defer: false
            )
            win.title = title
            win.center()
            win.isReleasedWhenClosed = false
            win.contentView = wv
            win.delegate = self
            webWindow = win
            webView = wv
        }
        webWindow?.title = title
        if let url = URL(string: "\(baseURLString())\(path)") {
            webView?.load(URLRequest(url: url))
        }
        NSApp.activate(ignoringOtherApps: true)
        webWindow?.makeKeyAndOrderFront(nil)
    }

    @objc private func openChatWindow() {
        showWebWindow(path: "/", title: "ForkMind Chat")
    }

    @objc private func openSettingsWindow() {
        showWebWindow(path: "/settings", title: "ForkMind Settings")
    }

    @objc private func openInBrowser() {
        if let url = URL(string: "\(baseURLString())/") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func toggleServer() {
        if serverProcess?.isRunning == true {
            stopServer()
        } else {
            startServer()
        }
    }

    @objc private func restartServer() {
        stopServer()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { [weak self] in
            self?.startServer()
        }
    }

    @objc private func toggleLaunchAtLogin() {
        let fm = FileManager.default
        if fm.fileExists(atPath: loginPlistPath) {
            try? fm.removeItem(atPath: loginPlistPath)
            loginItem.state = .off
        } else {
            let appExec = Bundle.main.executablePath ?? "/Applications/ForkMind.app/Contents/MacOS/ForkMind"
            let plist = """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
            <plist version="1.0">
            <dict>
                <key>Label</key>
                <string>com.forkmind.app</string>
                <key>ProgramArguments</key>
                <array>
                    <string>\(appExec)</string>
                </array>
                <key>RunAtLoad</key>
                <true/>
            </dict>
            </plist>
            """
            let dir = (loginPlistPath as NSString).deletingLastPathComponent
            try? fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try? plist.write(toFile: loginPlistPath, atomically: true, encoding: .utf8)
            loginItem.state = .on
        }
    }

    @objc private func openLogsFolder() {
        try? FileManager.default.createDirectory(at: logsDir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(logsDir)
    }

    @objc private func quitApp() {
        intentionalStop = true
        stopServer()
        NSApp.terminate(nil)
    }
}

let app = NSApplication.shared
let delegate = ForkMindAppDelegate()
app.delegate = delegate
app.run()
