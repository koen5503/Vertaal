"""
tests/test_deployment_contract.py

Comprehensive Deployment and FUSE Storage Isolation Contract Verification Suite.
Validates:
1. System dependency declarations for external installers (Contract 1)
2. FUSE storage isolation and safe byte-stream copying (Contract 2)
3. Model caching and re-use verification (Contract 3)
4. Shell script syntax validity (Contract 4)
5. UI dynamic column header mapping in index.html and viewer.html
"""

import hashlib
import os
import re
import subprocess
import unittest


class TestDeploymentContract(unittest.TestCase):
    """Rigorous contract validation for RunPod deployment scripts and UI templates."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.boot_sh_path = os.path.join(cls.project_root, "boot.sh")
        cls.setup_once_path = os.path.join(cls.project_root, "setup_once.sh")
        cls.req_pod_path = os.path.join(cls.project_root, "requirements-pod.txt")
        cls.index_html_path = os.path.join(cls.project_root, "templates", "index.html")
        cls.viewer_html_path = os.path.join(cls.project_root, "templates", "viewer.html")

        with open(cls.boot_sh_path, "r", encoding="utf-8") as f:
            cls.boot_src = f.read()

        with open(cls.setup_once_path, "r", encoding="utf-8") as f:
            cls.setup_src = f.read()

        with open(cls.index_html_path, "r", encoding="utf-8") as f:
            cls.index_src = f.read()

        with open(cls.viewer_html_path, "r", encoding="utf-8") as f:
            cls.viewer_src = f.read()

    # --------------------------------------------------------------------------
    # Contract 1: Systeem-afhankelijkheden
    # --------------------------------------------------------------------------
    def test_contract_1_system_dependencies(self):
        """Verify all tools required by external installers are declared in step [1/8]."""
        required_tools = ["zstd", "curl", "procps", "ffmpeg", "libsndfile1"]

        # 1. setup_once.sh step [1/8]
        step1_setup = re.search(r"=== \[1/8\].*?(?==== \[2/8\])", self.setup_src, re.DOTALL)
        self.assertIsNotNone(step1_setup, "setup_once.sh must contain step [1/8]")
        step1_setup_text = step1_setup.group(0)

        for tool in required_tools:
            self.assertIn(
                tool,
                step1_setup_text,
                f"setup_once.sh step [1/8] missing required tool: {tool}",
            )

        # 2. boot.sh step [1/8]
        step1_boot = re.search(r"=== \[1/8\].*?(?==== \[2/8\])", self.boot_src, re.DOTALL)
        self.assertIsNotNone(step1_boot, "boot.sh must contain step [1/8]")
        step1_boot_text = step1_boot.group(0)

        for tool in required_tools:
            self.assertIn(
                tool,
                step1_boot_text,
                f"boot.sh step [1/8] missing required tool: {tool}",
            )

    # --------------------------------------------------------------------------
    # Contract 2: FUSE Storage Isolation
    # --------------------------------------------------------------------------
    def test_contract_2_fuse_storage_isolation(self):
        """
        Verify scripts adhere to FUSE object storage restrictions:
        - No un-isolated `cp -r ... /workspace`
        - No `chmod` or `chown` calls targeting /workspace
        - No python virtual environments created on /workspace (must be on /root)
        - Safe byte-stream copyfileobj used for model staging
        """
        # Ensure no chmod / chown on workspace
        self.assertNotRegex(
            self.setup_src,
            r"(chmod|chown)\s+.*\/workspace",
            "setup_once.sh must not execute chmod or chown on /workspace",
        )
        self.assertNotRegex(
            self.boot_src,
            r"(chmod|chown)\s+.*\/workspace",
            "boot.sh must not execute chmod or chown on /workspace",
        )

        # Ensure no direct venv creation on /workspace
        self.assertNotIn(
            "python3 -m venv /workspace",
            self.setup_src,
            "setup_once.sh must not create venv on /workspace directly",
        )
        self.assertIn(
            "/root/venv",
            self.setup_src,
            "setup_once.sh must build venv on fast volatile local SSD (/root/venv)",
        )

        # Ensure pure byte-stream copying (copyfileobj) is used in setup_once.sh, but not in boot.sh
        self.assertIn(
            "copyfileobj",
            self.setup_src,
            "setup_once.sh must use copyfileobj byte-stream copier for /workspace",
        )
        self.assertNotIn(
            "copyfileobj",
            self.boot_src,
            "boot.sh must not run copyfileobj loops to copy multi-GB models on boot",
        )
        self.assertNotIn(
            "shutil.copytree",
            self.setup_src,
            "setup_once.sh must not use shutil.copytree due to FUSE copystat chmod restrictions",
        )
        self.assertNotIn(
            "shutil.copytree",
            self.boot_src,
            "boot.sh must not use shutil.copytree due to FUSE copystat chmod restrictions",
        )

    # --------------------------------------------------------------------------
    # Contract 3: Model Re-use Verification
    # --------------------------------------------------------------------------
    def test_contract_3_model_reuse_verification(self):
        """Verify setup_once.sh checks model presence before triggering heavy downloads."""
        # Whisper model check
        self.assertIn(
            '/workspace/models/faster-whisper-large-v3/model.bin"',
            self.setup_src,
            "setup_once.sh must verify model.bin before downloading Faster-Whisper",
        )

        # Ollama blobs check
        self.assertIn(
            "/workspace/models/ollama/blobs",
            self.setup_src,
            "setup_once.sh must verify Ollama blobs before pulling model",
        )

        # Ollama binary bundle caching & restore check (supporting .tar.zst alongside .tar)
        self.assertTrue(
            "/workspace/ollama_bundle.tar.zst" in self.setup_src or "/workspace/ollama_bundle.tar" in self.setup_src,
            "setup_once.sh must cache Ollama binaries to /workspace/ollama_bundle.tar.zst or .tar",
        )
        self.assertTrue(
            "Restoring Ollama engine from cached /workspace/ollama_bundle" in self.setup_src,
            "setup_once.sh must restore Ollama engine if bundle is cached on /workspace",
        )
        self.assertTrue(
            "/workspace/ollama_bundle.tar.zst" in self.boot_src or "/workspace/ollama_bundle.tar" in self.boot_src,
            "boot.sh must restore Ollama binaries from /workspace/ollama_bundle.tar.zst or .tar",
        )
        self.assertTrue(
            '[ -s "/workspace/ollama_bundle.tar.zst" ]' in self.boot_src or '[ -s "/workspace/ollama_bundle.tar" ]' in self.boot_src,
            "boot.sh must verify that ollama bundle is non-empty before extracting",
        )
        self.assertTrue(
            "/tmp/ollama_bundle.tar.zst" in self.setup_src or "/tmp/ollama_bundle.tar" in self.setup_src,
            "setup_once.sh must stage ollama bundle via /tmp to prevent partial writes",
        )
        self.assertTrue(
            "/tmp/ollama_bundle.tar.zst" in self.boot_src or "/tmp/ollama_bundle.tar" in self.boot_src,
            "boot.sh must stage ollama bundle via /tmp to prevent partial writes",
        )

    # --------------------------------------------------------------------------
    # Contract 4: Shell Syntax Verification
    # --------------------------------------------------------------------------
    def test_contract_4_shell_syntax(self):
        """Validate bash syntax for boot.sh and setup_once.sh using `bash -n`."""
        for script_name, script_path in [
            ("boot.sh", self.boot_sh_path),
            ("setup_once.sh", self.setup_once_path),
        ]:
            proc = subprocess.run(
                ["bash", "-n", script_path],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Bash syntax error in {script_name}:\n{proc.stderr}",
            )

    # --------------------------------------------------------------------------
    # UI Dynamic Column Headers & Language Display Mapping
    # --------------------------------------------------------------------------
    def test_dynamic_column_headers_in_templates(self):
        """Verify dynamic column headers, LANG_DISPLAY mapping, and element IDs in templates."""
        # 1. index.html checks
        self.assertIn("LANG_DISPLAY", self.index_src)
        self.assertIn("getLangLabel", self.index_src)
        self.assertIn("updateColumnHeaders", self.index_src)
        self.assertIn("header-source", self.index_src)
        self.assertIn("header-trans1", self.index_src)
        self.assertIn("header-trans3", self.index_src)
        self.assertIn("header-trans2", self.index_src)
        self.assertIn("header-trans4", self.index_src)

        # 2. viewer.html checks
        self.assertIn("LANG_DISPLAY", self.viewer_src)
        self.assertIn("getLangLabel", self.viewer_src)
        self.assertIn("updateLabels", self.viewer_src)
        self.assertIn("header-source", self.viewer_src)
        self.assertIn("header-trans1", self.viewer_src)
        self.assertIn("header-trans3", self.viewer_src)
        self.assertIn("header-trans2", self.viewer_src)
        self.assertIn("header-trans4", self.viewer_src)
        self.assertIn("label-source", self.viewer_src)
        self.assertIn("label-trans1", self.viewer_src)
        self.assertIn("label-trans3", self.viewer_src)
        self.assertIn("label-trans2", self.viewer_src)
        self.assertIn("label-trans4", self.viewer_src)

    def test_pod_adoption_and_telemetry_enhancements(self):
        """Verify pod adoption logic, removal of podResume, 5s polling, and telemetry timer."""
        runpod_engine_path = os.path.join(self.project_root, "core", "stt", "runpod_engine.py")
        telemetry_html_path = os.path.join(self.project_root, "templates", "telemetry.html")

        with open(runpod_engine_path, "r", encoding="utf-8") as f:
            runpod_src = f.read()

        with open(telemetry_html_path, "r", encoding="utf-8") as f:
            telemetry_src = f.read()

        # 1. Pod adoption check in manage_runpod_deployment
        self.assertIn("running_pods = [", runpod_src)
        self.assertIn("desiredStatus') == 'RUNNING'", runpod_src)
        self.assertIn("Found existing active pod", runpod_src)
        self.assertNotIn("podResume", runpod_src, "Legacy podResume mutation must be removed")

        # 2. Fast 5-second polling loop and elapsed time tracking
        self.assertIn("await asyncio.sleep(5)", runpod_src)
        self.assertIn("elapsed_sec", runpod_src)
        self.assertIn("verlopen", runpod_src)

        # 3. Telemetry boot timer and log accumulation
        self.assertIn('id="boot-timer-text"', telemetry_src)
        self.assertIn("startBootTimer", telemetry_src)
        self.assertIn("appendBootLogs", telemetry_src)
        self.assertIn("accumulatedBootLogs", telemetry_src)
        self.assertIn("connIndicator.innerText = '⏳ ' + data.stage;", telemetry_src)

        # 4. Streamed log deque buffer and removal of artificial 40-line cutoff
        self.assertIn("clean_lines = deque(maxlen=200)", runpod_src)
        self.assertNotIn("len(clean_lines) >= 40", runpod_src)

        # 5. Verify condense_runpod_logs parses latest step past 100 lines and filters curl noise
        from core.stt.runpod_engine import condense_runpod_logs
        mock_logs = "\n".join([f"line {i}: apt-get output" for i in range(80)])
        mock_logs += "\n=== [5/8] Extracting Python Virtual Environment to NVMe SSD (/root/venv) ===\n"
        mock_logs += "##O#- # 100.0%\n"
        mock_logs += "### 99.9%\n"
        mock_logs += "Restoring Ollama engine from Global Volume cache (1-2s)...\n"

        stage, recent_lines = condense_runpod_logs(mock_logs)
        self.assertIn("[5/8]", stage)
        self.assertIn("Ollama binaries herstellen", stage)
        self.assertNotIn("### 99.9%", recent_lines)

    def test_runpod_faster_whisper_logging_and_accuracy_configuration(self):
        """Verify Faster-Whisper maintains full accuracy parameters and latency timing logs in runpod_server.py."""
        runpod_server_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_server_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        # Whisper maintains full accuracy (standard beam search and prompt context preserved)
        self.assertIn('"task": "transcribe"', server_src)
        self.assertIn('transcribe_args["initial_prompt"] =', server_src)
        self.assertIn('last_transcript', server_src)
        self.assertIn('glossary_text', server_src)
        self.assertIn('"temperature": 0.0', server_src)
        self.assertIn('"condition_on_previous_text": False', server_src)

        # STT and LLM latency timing logs
        self.assertIn("[Whisper] Transcribed", server_src)
        self.assertIn("[Ollama] Translated", server_src)

        # Translation debouncing, chain_busy skip, and back-translation gating
        self.assertIn("active_chain_tasks", server_src)
        self.assertIn("chain_busy", server_src)
        self.assertIn('segment_status == "final"', server_src)
        self.assertIn("export OLLAMA_NUM_PARALLEL=3", self.boot_src)
        self.assertIn("export OLLAMA_LOAD_TIMEOUT=10m", self.boot_src)
        self.assertIn("def warmup_ollama", server_src)
        self.assertIn("warmup_ollama(OLLAMA_MODEL", server_src)

    def test_whisper_nvme_staging_and_path_resolution(self):
        """Verify Faster-Whisper is linked to /root/models in boot.sh via ln -sfn and resolved with local_files_only."""
        # 1. boot.sh checks
        self.assertIn("/root/models", self.boot_src)
        self.assertIn("/root/models/faster-whisper-large-v3", self.boot_src)
        self.assertIn("Linking Faster-Whisper large-v3 from /workspace to local SSD", self.boot_src)
        self.assertIn("ln -sfn /workspace/models/faster-whisper-large-v3 /root/models/faster-whisper-large-v3", self.boot_src)
        self.assertIn("export WHISPER_MODEL=/root/models/faster-whisper-large-v3", self.boot_src)

        # 2. runpod_server.py checks
        runpod_server_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_server_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        self.assertIn("resolve_whisper_model_path", server_src)
        self.assertIn("/root/models", server_src)
        self.assertIn("/workspace/models", server_src)
        self.assertIn("local_files_only=True", server_src)
        self.assertIn("[Whisper Init] Loading faster-whisper from local directory", server_src)
        self.assertIn("loaded into GPU in", server_src)

        # 3. Dynamic unit test of resolve_whisper_model_path logic
        import tempfile
        from unittest.mock import patch

        # Import or extract resolve_whisper_model_path
        namespace = {}
        exec(compile(
            """import os\nfrom typing import Optional\n""" +
            server_src[server_src.find("def resolve_whisper_model_path"):server_src.find("def load_whisper_model")],
            "runpod_server.py", "exec"
        ), namespace)
        resolve_func = namespace["resolve_whisper_model_path"]

        with tempfile.TemporaryDirectory() as tmp_root, tempfile.TemporaryDirectory() as tmp_ws:
            root_model = os.path.join(tmp_root, "faster-whisper-large-v3")
            ws_model = os.path.join(tmp_ws, "faster-whisper-large-v3")
            os.makedirs(root_model, exist_ok=True)
            os.makedirs(ws_model, exist_ok=True)

            with open(os.path.join(root_model, "model.bin"), "wb") as f:
                f.write(b"mock_model")
            with open(os.path.join(ws_model, "model.bin"), "wb") as f:
                f.write(b"mock_model")

            # Patch os.path.join to redirect /root/models and /workspace/models
            orig_join = os.path.join
            def mock_join(*args):
                if len(args) >= 2:
                    if args[0] == "/root/models":
                        return orig_join(tmp_root, *args[1:])
                    elif args[0] == "/workspace/models":
                        return orig_join(tmp_ws, *args[1:])
                return orig_join(*args)

            with patch("os.path.join", side_effect=mock_join):
                res = resolve_func("large-v3")
                self.assertIsNotNone(res)
                self.assertTrue(res.startswith(tmp_root), f"Expected /root/models preference, got {res}")

    def test_runpod_global_volume_reliability_risks(self):
        """
        Verify fixes for the 3 RunPod Global Volume Reliability Risks:
        1. Unguarded GitHub Raw CDN dependency on boot (guarded via /tmp, fallback URL, and reuse of existing files)
        2. Partial tarball corruption risk on /workspace/venv_bundle.tar (staged via /tmp, self-healing in boot.sh)
        3. Instant symlinks on /root for both Ollama and Faster-Whisper (ln -sfn directly to /workspace/models)
        """
        # Risk 1: GitHub Raw CDN Dependency & Staging via /tmp
        self.assertIn('REPO_BRANCH="${RUNPOD_REPO_BRANCH:-feature/local-mac-ai-pipeline}"', self.boot_src)
        self.assertIn('REPO_RAW="${RUNPOD_REPO_RAW:-https://raw.githubusercontent.com/koen5503/Vertaal/${REPO_BRANCH}}"', self.boot_src)
        self.assertIn('FALLBACK_REPO_RAW="https://raw.githubusercontent.com/koen5503/Vertaal/main"', self.boot_src)
        self.assertIn("sync_repo_file", self.boot_src)
        self.assertIn("/tmp/", self.boot_src)
        self.assertIn('sync_repo_file "setup_once.sh" "/workspace/setup_once.sh"', self.boot_src)
        self.assertIn('sync_repo_file "runpod_server.py" "/workspace/app/runpod_server.py"', self.boot_src)
        self.assertIn('[ -s "$dest_path" ]', self.boot_src)

        # Risk 2: venv_bundle atomic creation and self-healing (supporting .tar.zst alongside .tar)
        # setup_once.sh step 7 creates in /tmp first and checks non-empty
        self.assertTrue(
            'tar -I "zstd -1 -T0" -cf /tmp/venv_bundle.tar.zst -C /root venv' in self.setup_src
            or "tar -cf /tmp/venv_bundle.tar -C /root venv" in self.setup_src,
            "setup_once.sh must archive venv via /tmp",
        )
        self.assertTrue(
            '[ -s "/tmp/venv_bundle.tar.zst" ]' in self.setup_src or '[ -s "/tmp/venv_bundle.tar" ]' in self.setup_src,
            "setup_once.sh must verify non-empty venv archive in /tmp",
        )
        self.assertTrue(
            "cp -f /tmp/venv_bundle.tar.zst /workspace/venv_bundle.tar.zst" in self.setup_src
            or "cp -f /tmp/venv_bundle.tar /workspace/venv_bundle.tar" in self.setup_src,
            "setup_once.sh must copy venv bundle to /workspace",
        )

        # boot.sh step 2 checks for presence of venv_bundle (zst or tar)
        self.assertTrue(
            '[ ! -s "/workspace/venv_bundle.tar.zst" ]' in self.boot_src or '[ ! -s "/workspace/venv_bundle.tar" ]' in self.boot_src,
            "boot.sh must check for presence of venv bundle on /workspace",
        )
        # boot.sh step 5 self-heals by running setup_once.sh if extraction fails or python binary is missing
        step5_boot = re.search(r"=== \[5/8\].*?(?==== \[6/8\])", self.boot_src, re.DOTALL)
        self.assertIsNotNone(step5_boot)
        step5_text = step5_boot.group(0)
        self.assertIn("setup_once.sh", step5_text)
        self.assertTrue(
            "rm -f /workspace/venv_bundle.tar" in step5_text or "rm -f /workspace/venv_bundle.tar.zst" in step5_text,
            "boot.sh must clean up corrupt venv bundle",
        )
        self.assertIn("/root/venv/bin/python3", step5_text)

        # Risk 3: Instant symlinks on /root for both Ollama and Faster-Whisper
        self.assertIn("mkdir -p /root/app /tmp/hf_cache /tmp/torch_cache /root/.ollama /root/models", self.boot_src)
        self.assertIn("ln -sfn /workspace/models/ollama /root/.ollama/models", self.boot_src)
        self.assertIn("ln -sfn /workspace/models/faster-whisper-large-v3 /root/models/faster-whisper-large-v3", self.boot_src)
        self.assertIn("export OLLAMA_MODELS=/root/.ollama/models", self.boot_src)
        self.assertIn("export WHISPER_MODEL=/root/models/faster-whisper-large-v3", self.boot_src)

    def test_bundle_version_manifest_and_python_coupling_guard(self):
        """
        Verify Bundle Version Manifest, Legacy Adoption, and Intentional Upgrade Guard:
        1. BUNDLE_VERSION='2026.11.1+${sha8}' defined dynamically in both boot.sh and setup_once.sh
        2. setup_once.sh writes /workspace/.bundle_version upon successful archiving
        3. Case A: boot.sh adopts BUNDLE_VERSION for legacy bundles when .bundle_version is missing
        4. Case B: boot.sh detects intentional upgrade and runs setup_once.sh when FOUND_BUNDLE_VER != BUNDLE_VERSION
        5. boot.sh does NOT wipe existing venv_bundle with rm -f before setup_once.sh
        6. boot.sh checks container OS vs venv python minor version and warns instead of destructive wipe
        7. bash -n boot.sh & setup_once.sh syntax validity
        """
        # 1. BUNDLE_VERSION constant & dynamic sha8 binding
        boot_ollama_match = re.search(r'OLLAMA_VERSION="([^"]+)"', self.boot_src)
        setup_ollama_match = re.search(r'OLLAMA_VERSION="([^"]+)"', self.setup_src)
        self.assertIsNotNone(boot_ollama_match, "OLLAMA_VERSION must be defined in boot.sh")
        self.assertIsNotNone(setup_ollama_match, "OLLAMA_VERSION must be defined in setup_once.sh")
        self.assertEqual(boot_ollama_match.group(1), setup_ollama_match.group(1), "OLLAMA_VERSION must match between boot.sh and setup_once.sh")
        ollama_ver = boot_ollama_match.group(1)

        with open(self.req_pod_path, "rb") as f:
            req_bytes = f.read()
        expected_sha8 = hashlib.sha256(req_bytes + b"\nOLLAMA_VERSION=" + ollama_ver.encode()).hexdigest()[:8]
        expected_bundle_ver = f"2026.11.2+{expected_sha8}"

        self.assertIn(f'BUNDLE_VERSION="{expected_bundle_ver}"', self.boot_src)
        self.assertIn(f'BUNDLE_VERSION="{expected_bundle_ver}"', self.setup_src)

        # 2. setup_once.sh manifest write
        self.assertIn('echo "$BUNDLE_VERSION" > /workspace/.bundle_version', self.setup_src)

        # 3. Case A: Legacy volume adoption
        version_check_match = re.search(
            r"# Bundle Version Manifest Check:.*?(?=\necho \"=== \[3/8\])",
            self.boot_src,
            re.DOTALL,
        )
        self.assertIsNotNone(version_check_match, "Bundle version manifest check block must exist")
        version_check_block = version_check_match.group(0)

        self.assertIn("[ ! -f /workspace/.bundle_version ]", version_check_block)
        self.assertIn("Adopting BUNDLE_VERSION", version_check_block)
        self.assertIn('echo "$BUNDLE_VERSION" > /workspace/.bundle_version', version_check_block)

        # 4. Case B: Intentional version upgrade runs setup_once.sh without pre-emptive rm
        self.assertIn('[ -n "$FOUND_BUNDLE_VER" ] && [ "$FOUND_BUNDLE_VER" != "$BUNDLE_VERSION" ]', version_check_block)
        self.assertTrue(
            "run_setup_once" in version_check_block or "bash /workspace/setup_once.sh" in version_check_block,
            "Intentional version upgrade must run setup_once.sh via run_setup_once",
        )
        self.assertNotIn(
            "rm -f /workspace/venv_bundle",
            version_check_block,
            "boot.sh must never wipe existing venv_bundle on version mismatch before setup_once.sh",
        )

        # 5. boot.sh python minor version guard
        self.assertIn("SYS_PY_VER=$(python3 -c", self.boot_src)
        self.assertIn("sys.version_info.major", self.boot_src)
        self.assertIn("sys.version_info.minor", self.boot_src)
        self.assertIn("VENV_PY_VER=", self.boot_src)
        self.assertIn('if [ -n "$SYS_PY_VER" ] && [ -n "$VENV_PY_VER" ] && [ "$SYS_PY_VER" != "$VENV_PY_VER" ]; then', self.boot_src)
        self.assertIn("Python minor version difference detected", self.boot_src)
        self.assertIn("import fastapi, uvicorn, faster_whisper, ollama", self.boot_src)
        self.assertNotIn(
            "rm -rf /root/venv /workspace/venv_bundle.tar.zst /workspace/venv_bundle.tar /workspace/.bundle_version",
            self.boot_src,
        )

        # 6. Syntax check boot.sh & setup_once.sh
        for script_name in ["boot.sh", "setup_once.sh"]:
            script_path = os.path.join(self.project_root, script_name)
            res = subprocess.run(["bash", "-n", script_path], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n {script_name} failed: {res.stderr}")

    def test_pinned_pod_dependencies_and_ollama_guard(self):
        """
        Verify pinned, reproducible pod environment (Part B - U1):
        1. requirements-pod.txt exists and contains all 11 required packages with exact == pins.
        2. setup_once.sh contains no bare unpinned pip install <pkg> and installs via -r /workspace/app/requirements-pod.txt.
        3. OLLAMA_VERSION is defined identically in boot.sh and setup_once.sh and passed to install.sh.
        4. No bare 'install.sh | sh' remains in either script.
        5. requirements-pod.txt sync is called in setup_once.sh and boot.sh.
        6. bash -n boot.sh and bash -n setup_once.sh pass cleanly.
        """
        required_packages = {
            "fastapi": "0.115.6",
            "uvicorn": "0.32.1",
            "websockets": "13.1",
            "faster-whisper": "1.1.1",
            "ctranslate2": "4.8.4",
            "ollama": "0.4.7",
            "numpy": "1.26.4",
            "huggingface_hub": "0.27.1",
            "av": "14.0.1",
            "tokenizers": "0.21.0",
            "onnxruntime": "1.20.1",
            "hf-transfer": "0.1.9",
        }

        # 1. requirements-pod.txt verification
        self.assertTrue(os.path.exists(self.req_pod_path), "requirements-pod.txt must exist")
        with open(self.req_pod_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

        found_packages = {}
        for line in lines:
            self.assertIn("==", line, f"Package pin in requirements-pod.txt must use exact ==: '{line}'")
            pkg_name, pkg_ver = line.split("==", 1)
            found_packages[pkg_name.strip()] = pkg_ver.strip()

        self.assertEqual(
            set(found_packages.keys()),
            set(required_packages.keys()),
            "requirements-pod.txt must contain all 12 required packages",
        )
        for pkg, expected_ver in required_packages.items():
            self.assertEqual(
                found_packages[pkg],
                expected_ver,
                f"Version mismatch for {pkg} in requirements-pod.txt",
            )

        # 2. setup_once.sh pip install contract
        self.assertIn(
            "/root/venv/bin/pip install --no-cache-dir -r /workspace/app/requirements-pod.txt",
            self.setup_src,
            "setup_once.sh must install dependencies from requirements-pod.txt",
        )
        non_comment_lines = [l.strip() for l in self.setup_src.splitlines() if not l.strip().startswith("#")]
        pip_lines = [l for l in non_comment_lines if "pip install" in l]
        self.assertTrue(len(pip_lines) > 0, "setup_once.sh must contain at least one pip install invocation")
        for pl in pip_lines:
            self.assertIn("-r", pl, f"setup_once.sh must not contain bare unpinned pip install <pkg>: {pl}")
        self.assertIn("/root/venv/bin/pip freeze", self.setup_src)

        # 3. OLLAMA_VERSION and install.sh pin
        self.assertIn('OLLAMA_VERSION="0.40.25"', self.boot_src)
        self.assertIn('OLLAMA_VERSION="0.40.25"', self.setup_src)
        self.assertIn('curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh', self.boot_src)
        self.assertIn('curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh', self.setup_src)
        self.assertNotIn("https://ollama.com/install.sh | sh", self.boot_src)
        self.assertNotIn("https://ollama.com/install.sh | sh", self.setup_src)
        self.assertIn("rm -rf /workspace/.setup.lock 2>/dev/null || true", self.boot_src)

        # 3b. gemma3:12b manifest check & pull in setup_once.sh + disk cleanup + version-scoped circuit breaker reset
        self.assertIn(
            '[ -f "/workspace/models/ollama/manifests/registry.ollama.ai/library/gemma3/12b" ]',
            self.setup_src,
            "setup_once.sh must check specifically for the gemma3/12b manifest",
        )
        self.assertIn("ollama pull gemma3:12b", self.setup_src)
        self.assertIn("rm -rf /root/.ollama/models", self.setup_src)
        self.assertIn(".setup_failures_version", self.boot_src)

        # 4. requirements-pod.txt sync
        self.assertIn('sync_repo_file "requirements-pod.txt" "/workspace/app/requirements-pod.txt"', self.boot_src)
        self.assertIn('sync_repo_file "requirements-pod.txt" "/workspace/app/requirements-pod.txt"', self.setup_src)

    def test_dynamic_repository_branch_and_boot_cmd(self):
        """
        Verify dynamic branch configuration and RUNPOD_BOOT_CMD:
        1. RUNPOD_REPO_BRANCH in boot.sh and setup_once.sh defaulting to feature branch
        2. Fallback to main branch, skipping duplicate curl if REPO_BRANCH == 'main'
        3. RUNPOD_BOOT_CMD in runpod_engine.py supports RUNPOD_REPO_BRANCH and main fallback
        """
        from core.stt.runpod_engine import RUNPOD_BOOT_CMD, RUNPOD_OVERRIDE_CMD

        self.assertIn('REPO_BRANCH="${RUNPOD_REPO_BRANCH:-feature/local-mac-ai-pipeline}"', self.boot_src)
        self.assertIn('REPO_BRANCH="${RUNPOD_REPO_BRANCH:-feature/local-mac-ai-pipeline}"', self.setup_src)
        self.assertIn('[ "$REPO_BRANCH" != "main" ]', self.boot_src)
        self.assertIn('[ "$REPO_BRANCH" != "main" ]', self.setup_src)

        self.assertIn("bash -c", RUNPOD_BOOT_CMD)
        self.assertIn("${RUNPOD_REPO_BRANCH:-feature/local-mac-ai-pipeline}", RUNPOD_BOOT_CMD)
        self.assertIn("koen5503/Vertaal/main/boot.sh", RUNPOD_BOOT_CMD)
        self.assertEqual(RUNPOD_OVERRIDE_CMD, RUNPOD_BOOT_CMD)

    def test_ensure_template_http_ports_rest_v2_and_graphql_paths(self):
        """
        Verify ensure_template_http_ports handles REST API v2 primary and GraphQL fallback:
        - REST API v2 primary success with 8000/http (no GraphQL calls)
        - REST API v2 404 falling back gracefully to GraphQL query + mutation
        - Exception safety: network/parsing failure never raises unhandled exception
        """
        import json
        import urllib.error
        from unittest.mock import MagicMock, patch
        from core.stt.runpod_engine import RunPodSTTEngine

        mock_engine = MagicMock()
        stt = RunPodSTTEngine(engine=mock_engine)

        # 1. REST API v2 primary success path (returns 8000/http directly)
        mock_v2_resp = MagicMock()
        mock_v2_resp.status = 200
        mock_v2_resp.headers = {}
        mock_v2_resp.read.return_value = json.dumps({
            "template": {
                "id": "tmpl-v2-ok",
                "ports": "8000/http",
                "name": "ondertitels-v2"
            }
        }).encode("utf-8")
        mock_v2_resp.__enter__.return_value = mock_v2_resp

        with patch("urllib.request.urlopen", return_value=mock_v2_resp) as mock_urlopen:
            success = stt.ensure_template_http_ports("test-key", "tmpl-v2-ok")
            self.assertTrue(success)
            self.assertEqual(mock_urlopen.call_count, 1)

        # 2. REST API v2 404 fallback to GraphQL query + mutation
        gql_query_resp = {
            "data": {
                "myself": {
                    "podTemplates": [{
                        "id": "tmpl-fallback-gql",
                        "ports": "8000/tcp",
                        "name": "ondertitels-gql",
                        "imageName": "runpod/pytorch:2.1.0",
                        "containerDiskInGb": 20,
                        "volumeInGb": 20,
                        "volumeMountPath": "/workspace",
                        "dockerArgs": "",
                        "env": []
                    }]
                }
            }
        }
        gql_mut_resp = {
            "data": {
                "saveTemplate": {
                    "id": "tmpl-fallback-gql",
                    "ports": "8000/http"
                }
            }
        }

        routed_urls = []
        captured_mutations = []
        def router(req, timeout=10.0):
            routed_urls.append(req.full_url)
            if "/v2/templates" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            if "graphql" in req.full_url:
                body = json.loads(req.data.decode("utf-8"))
                mock_r = MagicMock()
                mock_r.status = 200
                mock_r.headers = {}
                if "podTemplates" in body["query"]:
                    mock_r.read.return_value = json.dumps(gql_query_resp).encode("utf-8")
                else:
                    captured_mutations.append(body["query"])
                    mock_r.read.return_value = json.dumps(gql_mut_resp).encode("utf-8")
                mock_r.__enter__.return_value = mock_r
                return mock_r
            raise RuntimeError(f"Unexpected URL: {req.full_url}")

        with patch("urllib.request.urlopen", side_effect=router):
            success = stt.ensure_template_http_ports("test-key", "tmpl-fallback-gql")
            self.assertTrue(success)
            # Must have attempted REST v2 first, then GraphQL query and mutation
            self.assertTrue(any("/v2/templates" in u for u in routed_urls))
            self.assertTrue(any("graphql" in u for u in routed_urls))
            self.assertEqual(len(captured_mutations), 1)
            self.assertIn("containerDiskInGb: 40", captured_mutations[0])

        # 2b. REST API v2 returns 8000/http but containerDiskInGb=20 (<40) -> upgrades disk to 40 via GraphQL mutation
        disk_upgrade_mutations = []
        def router_low_disk(req, timeout=10.0):
            mock_r = MagicMock()
            mock_r.status = 200
            mock_r.headers = {}
            if "/v2/templates" in req.full_url:
                mock_r.read.return_value = json.dumps({
                    "id": "tmpl-low-disk",
                    "name": "ondertitels-low-disk",
                    "imageName": "runpod/pytorch:2.4.0",
                    "ports": "8000/http",
                    "containerDiskInGb": 20,
                    "volumeInGb": 0,
                    "volumeMountPath": "/workspace",
                }).encode("utf-8")
            else:
                body = json.loads(req.data.decode("utf-8"))
                disk_upgrade_mutations.append(body["query"])
                mock_r.read.return_value = json.dumps(gql_mut_resp).encode("utf-8")
            mock_r.__enter__.return_value = mock_r
            return mock_r

        with patch("urllib.request.urlopen", side_effect=router_low_disk):
            self.assertTrue(stt.ensure_template_http_ports("test-key", "tmpl-low-disk"))
            self.assertEqual(len(disk_upgrade_mutations), 1)
            self.assertIn("containerDiskInGb: 40", disk_upgrade_mutations[0])
            self.assertIn('ports: "8000/http"', disk_upgrade_mutations[0])

        # 2c. Exact RunPod REST v2 JSON shape (ports as list, disk=20, image, args, env as dict) -> hydrates/normalizes to valid GraphQL saveTemplate
        rest_v2_live_shape = {
            "id": "q1w7juynsy",
            "name": "ondertitels",
            "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
            "disk": 20,
            "ports": ["8000/http"],
            "args": "bash -c 'bash /workspace/boot.sh'",
            "env": {"MAX_RUN_TIME_SEC": "7200", "WHISPER_MODEL": "large-v3"},
        }
        live_shape_gql_queries = []
        live_shape_mutations = []

        def router_rest_v2_live_shape(req, timeout=10.0):
            mock_r = MagicMock()
            mock_r.status = 200
            mock_r.headers = {}
            if "/v2/templates" in req.full_url:
                mock_r.read.return_value = json.dumps(rest_v2_live_shape).encode("utf-8")
            else:
                body = json.loads(req.data.decode("utf-8"))
                if "podTemplates" in body["query"]:
                    live_shape_gql_queries.append(body["query"])
                    # Simulate GraphQL hydrate returning empty so REST v2 normalization path is also exercised
                    mock_r.read.return_value = json.dumps({"data": {"myself": {"podTemplates": []}}}).encode("utf-8")
                else:
                    live_shape_mutations.append(body["query"])
                    mock_r.read.return_value = json.dumps(gql_mut_resp).encode("utf-8")
            mock_r.__enter__.return_value = mock_r
            return mock_r

        with patch("urllib.request.urlopen", side_effect=router_rest_v2_live_shape):
            self.assertTrue(stt.ensure_template_http_ports("test-key", "q1w7juynsy"))
            self.assertEqual(len(live_shape_gql_queries), 1)
            self.assertEqual(len(live_shape_mutations), 1)
            mut = live_shape_mutations[0]
            self.assertIn('imageName: "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"', mut)
            self.assertIn("containerDiskInGb: 40", mut)
            self.assertIn("volumeInGb: 0", mut)
            self.assertIn('dockerArgs: "bash -c \'bash /workspace/boot.sh\'"', mut)
            self.assertIn('ports: "8000/http"', mut)
            self.assertIn('{key: "MAX_RUN_TIME_SEC", value: "7200"}', mut)
            self.assertIn('{key: "WHISPER_MODEL", value: "large-v3"}', mut)

        # 2d. Exact RunPod REST v2 JSON shape with ports=["8000/http"] and disk=40 -> returns True without calling GraphQL
        rest_v2_ok_calls = []

        def router_rest_v2_ok(req, timeout=10.0):
            rest_v2_ok_calls.append(req.full_url)
            mock_r = MagicMock()
            mock_r.status = 200
            mock_r.headers = {}
            mock_r.read.return_value = json.dumps({
                **rest_v2_live_shape,
                "disk": 40,
            }).encode("utf-8")
            mock_r.__enter__.return_value = mock_r
            return mock_r

        with patch("urllib.request.urlopen", side_effect=router_rest_v2_ok):
            self.assertTrue(stt.ensure_template_http_ports("test-key", "q1w7juynsy"))
            self.assertEqual(len(rest_v2_ok_calls), 1)
            self.assertIn("/v2/templates/q1w7juynsy", rest_v2_ok_calls[0])
            self.assertFalse(any("graphql" in u for u in rest_v2_ok_calls))

        # 3. Exception guard: unexpected error never throws
        def crashing_urlopen(req, timeout=10.0):
            raise OSError("Network connection lost")

        with patch("urllib.request.urlopen", side_effect=crashing_urlopen):
            # Must return False gracefully without raising
            success = stt.ensure_template_http_ports("test-key", "tmpl-crash")
            self.assertFalse(success)

    def test_boot_and_setup_synchronize_core_package(self):
        """Verify boot.sh and setup_once.sh synchronize all core/ package files to /workspace/app/core/."""
        core_files = [
            "core/__init__.py",
            "core/engine.py",
            "core/translation.py",
            "core/audio.py",
            "core/utils.py",
            "core/stt/__init__.py",
            "core/stt/base.py",
            "core/stt/cloud_engine.py",
            "core/stt/local_engine.py",
            "core/stt/runpod_engine.py",
        ]

        # 1. boot.sh step [2/8]
        self.assertIn("mkdir -p /workspace/app/core /workspace/app/core/stt", self.boot_src)
        for cf in core_files:
            self.assertIn(cf, self.boot_src, f"boot.sh missing sync for {cf}")
        self.assertIn('sync_repo_file "$core_file" "/workspace/app/$core_file"', self.boot_src)

        # 2. setup_once.sh step [8/8]
        self.assertIn("mkdir -p /workspace/app /workspace/app/core /workspace/app/core/stt", self.setup_src)
        for cf in core_files:
            self.assertIn(cf, self.setup_src, f"setup_once.sh missing sync for {cf}")
        self.assertIn('sync_repo_file "$core_file" "/workspace/app/$core_file"', self.setup_src)

    def test_atomic_bundle_migration_pattern(self):
        """Verify atomic preemption-safe migration and staging patterns in boot.sh and setup_once.sh using .tar.zst.tmp, zstd -t, and mv -f."""
        # 1. Orphaned tmp cleanup in step [4/8]
        step4_boot = re.search(r"=== \[4/8\].*?(?==== \[5/8\])", self.boot_src, re.DOTALL)
        self.assertIsNotNone(step4_boot)
        self.assertIn("find /workspace -maxdepth 1 -name \"*.tmp\" -mmin +30 -delete", step4_boot.group(0))

        # 2. Background migration block verification
        migration_block = re.search(r"# Background Auto-Migration:.*?(?=\necho \"Launching Live Translation Server)", self.boot_src, re.DOTALL)
        self.assertIsNotNone(migration_block)
        mig_code = migration_block.group(0)

        # Staging file on FUSE:
        self.assertIn("cp -f /tmp/venv_bundle.tar.zst /workspace/venv_bundle.tar.zst.tmp", mig_code)
        # Verify archive integrity:
        self.assertIn("if zstd -t /workspace/venv_bundle.tar.zst.tmp >/dev/null 2>&1; then", mig_code)
        # Atomic POSIX rename on /workspace:
        self.assertIn("mv -f /workspace/venv_bundle.tar.zst.tmp /workspace/venv_bundle.tar.zst", mig_code)
        self.assertIn("rm -f /workspace/venv_bundle.tar", mig_code)

        # Identical atomic pattern for ollama_bundle:
        self.assertIn("cp -f /tmp/ollama_bundle.tar.zst /workspace/ollama_bundle.tar.zst.tmp", mig_code)
        self.assertIn("if zstd -t /workspace/ollama_bundle.tar.zst.tmp >/dev/null 2>&1; then", mig_code)
        self.assertIn("mv -f /workspace/ollama_bundle.tar.zst.tmp /workspace/ollama_bundle.tar.zst", mig_code)
        self.assertIn("rm -f /workspace/ollama_bundle.tar", mig_code)

        # 3. boot.sh Step [3/8] Ollama caching fallback atomic staging
        step3_boot = re.search(r"=== \[3/8\].*?(?==== \[4/8\])", self.boot_src, re.DOTALL)
        self.assertIsNotNone(step3_boot)
        step3_boot_code = step3_boot.group(0)
        self.assertIn("cp -f /tmp/ollama_bundle.tar.zst /workspace/ollama_bundle.tar.zst.tmp", step3_boot_code)
        self.assertIn("if zstd -t /workspace/ollama_bundle.tar.zst.tmp >/dev/null 2>&1; then", step3_boot_code)
        self.assertIn("mv -f /workspace/ollama_bundle.tar.zst.tmp /workspace/ollama_bundle.tar.zst", step3_boot_code)

        # 4. setup_once.sh Step [2/8] Ollama bundle atomic staging
        step2_setup = re.search(r"=== \[2/8\].*?(?==== \[3/8\])", self.setup_src, re.DOTALL)
        self.assertIsNotNone(step2_setup)
        step2_setup_code = step2_setup.group(0)
        self.assertIn("cp -f /tmp/ollama_bundle.tar.zst /workspace/ollama_bundle.tar.zst.tmp", step2_setup_code)
        self.assertIn("if zstd -t /workspace/ollama_bundle.tar.zst.tmp >/dev/null 2>&1; then", step2_setup_code)
        self.assertIn("mv -f /workspace/ollama_bundle.tar.zst.tmp /workspace/ollama_bundle.tar.zst", step2_setup_code)

        # 5. setup_once.sh Step [7/8] venv bundle atomic staging with integrity check
        step7_setup = re.search(r"=== \[7/8\].*?(?==== \[8/8\])", self.setup_src, re.DOTALL)
        self.assertIsNotNone(step7_setup)
        step7_setup_code = step7_setup.group(0)
        self.assertIn("cp -f /tmp/venv_bundle.tar.zst /workspace/venv_bundle.tar.zst.tmp", step7_setup_code)
        self.assertIn("if zstd -t /workspace/venv_bundle.tar.zst.tmp >/dev/null 2>&1; then", step7_setup_code)
        self.assertIn("mv -f /workspace/venv_bundle.tar.zst.tmp /workspace/venv_bundle.tar.zst", step7_setup_code)
        self.assertNotIn('echo "$BUNDLE_VERSION" > /workspace/.bundle_version', step7_setup_code)

        # 6. setup_once.sh Step [8/8] writes .bundle_version manifest after staging succeeds
        step8_setup = re.search(r"=== \[8/8\].*", self.setup_src, re.DOTALL)
        self.assertIsNotNone(step8_setup)
        step8_setup_code = step8_setup.group(0)
        self.assertIn('echo "$BUNDLE_VERSION" > /workspace/.bundle_version', step8_setup_code)

    def test_runpod_server_logic_deduplication_imports_core(self):
        """Verify runpod_server.py imports filtering and translation logic from core package."""
        runpod_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        self.assertIn("from core.translation import (", server_src)
        self.assertIn("build_translation_system_prompt", server_src)
        self.assertIn("build_translation_user_message", server_src)
        self.assertIn("clean_translation_meta", server_src)
        self.assertIn("compute_num_predict", server_src)
        self.assertIn("is_expansion_anomaly", server_src)
        self.assertIn("LANG_NAMES", server_src)
        self.assertIn("from core.stt.local_engine import (", server_src)
        self.assertIn("TAIL_HALLUCINATION_PATTERN", server_src)
        self.assertIn("NOISE_HALLUCINATION_PHRASES", server_src)
        self.assertIn("BROADCAST_CREDIT_PATTERN", server_src)
        self.assertIn("filter_anti_hallucination", server_src)

    def test_warmup_ollama_timeout_and_retry(self):
        """Verify warmup_ollama has timeout >= 1000s, retries on transient errors, and logs gracefully."""
        runpod_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        # Contract verification
        self.assertIn('def warmup_ollama(model_name: str, host: str = "http://127.0.0.1:11434", max_retries: int = 2):', server_src)
        match = re.search(r"urllib\.request\.urlopen\(req,\s*timeout=(\d+)\)", server_src)
        self.assertIsNotNone(match, "urlopen in runpod_server.py must specify timeout")
        timeout_val = int(match.group(1))
        self.assertGreaterEqual(timeout_val, 1000, f"warmup_ollama timeout must be >= 1000s, found {timeout_val}")

        # Dynamic simulation of retry and fallback
        import json
        import logging
        import time
        from unittest.mock import MagicMock, patch

        warmup_start = server_src.find("def warmup_ollama")
        warmup_end = server_src.find("# Parallel GPU initialization", warmup_start)
        if warmup_end == -1:
            warmup_end = server_src.find("ollama_ready = warmup_ollama(OLLAMA_MODEL", warmup_start)
        if warmup_end == -1:
            warmup_end = server_src.find("warmup_ollama(OLLAMA_MODEL", warmup_start)
        warmup_code = server_src[warmup_start:warmup_end]

        from core.translation import build_translation_system_prompt, build_translation_user_message
        namespace = {
            "urllib": __import__("urllib.request"),
            "json": json,
            "logging": logging,
            "time": time,
            "OLLAMA_USE_MMAP": False,
            "build_translation_system_prompt": build_translation_system_prompt,
            "build_translation_user_message": build_translation_user_message,
        }
        exec(compile(warmup_code, "runpod_server.py", "exec"), namespace)
        warmup_func = namespace["warmup_ollama"]

        # 1. First attempt fails, second attempt succeeds
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__enter__.return_value = mock_resp

        calls = [0]
        def mock_urlopen(req, timeout=None):
            calls[0] += 1
            if calls[0] == 1:
                raise OSError("Connection reset by peer")
            return mock_resp

        with patch("urllib.request.urlopen", side_effect=mock_urlopen), patch("time.sleep") as mock_sleep:
            res = warmup_func("test-model", host="http://127.0.0.1:11434", max_retries=2)
            self.assertTrue(res)
            self.assertEqual(calls[0], 2)
            mock_sleep.assert_called_once_with(3.0)

        # 2. Both attempts fail -> returns False without unhandled exception
        calls[0] = 0
        def fail_urlopen(req, timeout=None):
            calls[0] += 1
            raise TimeoutError("timed out waiting for llama-server to start")

        with patch("urllib.request.urlopen", side_effect=fail_urlopen), patch("time.sleep"):
            res = warmup_func("test-model", host="http://127.0.0.1:11434", max_retries=2)
            self.assertFalse(res)
            self.assertEqual(calls[0], 2)

    def test_process_translation_chain_shield_and_timeout(self):
        """Verify process_translation_chain shields prev_task with timeout=3.0 and translate_text returns text on error."""
        runpod_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        # Contract check: bounded wait on shielded prev_task
        self.assertIn("await asyncio.wait_for(asyncio.shield(prev_task), timeout=3.0)", server_src)

        # Contract check: translate_text error logging and raw text fallback
        self.assertIn('logging.error(f"[Ollama] Translation Error ({source_code}->{target_code}): {type(e).__name__}: {e}")', server_src)
        self.assertIn("return text", server_src)

        # Contract check: reference counted busy tracking and suppression logic
        self.assertIn("chain_active_count", server_src)
        self.assertIn("chain_task_gen", server_src)
        self.assertIn("latest_final_seg", server_src)
        self.assertIn("chain_active_count[col_key_1] = max(0, chain_active_count[col_key_1] - 1)", server_src)
        self.assertIn("chain_busy[col_key_1] = (chain_active_count[col_key_1] > 0)", server_src)
        self.assertIn("is_superseded", server_src)
        self.assertIn("Suppressed stale interim translation", server_src)

        # Dynamic simulation of shield and bounded wait behavior
        import asyncio
        import time

        async def run_shield_test():
            # A previous task that takes 0.5 seconds (simulating a slow/stalled LLM translation)
            prev_task_started = asyncio.Event()
            prev_task_finished = asyncio.Event()

            async def slow_prev_translation():
                prev_task_started.set()
                await asyncio.sleep(0.5)
                prev_task_finished.set()
                return "finished late"

            prev_task = asyncio.create_task(slow_prev_translation())
            await prev_task_started.wait()

            # The current task waits with a bounded timeout (here 0.05s) using the exact same shield pattern
            t0 = time.time()
            if prev_task and not prev_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(prev_task), timeout=0.05)
                except Exception:
                    pass
            elapsed = time.time() - t0

            # Must have returned immediately at ~0.05s, NOT blocked for 0.5s
            self.assertLess(elapsed, 0.3)
            # prev_task must NOT be cancelled (because of asyncio.shield)
            self.assertFalse(prev_task.cancelled())
            self.assertFalse(prev_task.done())

            # Await completion cleanly
            await prev_task
            self.assertTrue(prev_task_finished.is_set())

        asyncio.run(run_shield_test())

        # Dynamic simulation of reference-counted chain_busy and stale interim suppression
        async def run_reference_count_and_suppression_test():
            chain_active_count = {"trans1": 0, "trans2": 0}
            chain_busy = {"trans1": False, "trans2": False}
            chain_task_gen = {"trans1": 0, "trans2": 0}
            latest_final_seg = {}
            dispatched = []

            async def mock_translate(text, delay=0.01):
                await asyncio.sleep(delay)
                return f"trans_{text}"

            async def process_chain_sim(col_key_1, seg_id, status, text, prev_task, my_gen, delay=0.01):
                chain_active_count[col_key_1] += 1
                chain_busy[col_key_1] = True
                try:
                    if prev_task and not prev_task.done():
                        try:
                            await asyncio.wait_for(asyncio.shield(prev_task), timeout=0.05)
                        except Exception:
                            pass

                    t1 = await mock_translate(text, delay=delay)
                    is_superseded = (
                        status == "interim"
                        and (
                            latest_final_seg.get(col_key_1) == seg_id
                            or my_gen < chain_task_gen.get(col_key_1, 0)
                        )
                    )
                    if is_superseded:
                        return

                    dispatched.append({"id": seg_id, "status": status, "text": t1})
                finally:
                    chain_active_count[col_key_1] = max(0, chain_active_count[col_key_1] - 1)
                    chain_busy[col_key_1] = (chain_active_count[col_key_1] > 0)

            # 1. Test reference-counted chain_busy when prev_task times out
            # Task 1 (slow, delay 0.2s)
            chain_task_gen["trans1"] += 1
            gen1 = chain_task_gen["trans1"]
            task1 = asyncio.create_task(process_chain_sim("trans1", "seg1", "interim", "hello", None, gen1, delay=0.2))
            await asyncio.sleep(0.01) # let task1 enter
            self.assertEqual(chain_active_count["trans1"], 1)
            self.assertTrue(chain_busy["trans1"])

            # Task 2 (final seg1, timeout 0.05s triggers, delay 0.3s)
            chain_task_gen["trans1"] += 1
            gen2 = chain_task_gen["trans1"]
            latest_final_seg["trans1"] = "seg1"
            task2 = asyncio.create_task(process_chain_sim("trans1", "seg1", "final", "hello world", task1, gen2, delay=0.3))

            # Wait 0.1s: task2 timed out waiting for task1, both are active!
            await asyncio.sleep(0.1)
            self.assertEqual(chain_active_count["trans1"], 2)
            self.assertTrue(chain_busy["trans1"])

            # Wait another 0.15s (total 0.25s): task1 finishes at ~0.20s
            await asyncio.sleep(0.15)
            self.assertTrue(task1.done())
            self.assertFalse(task2.done())
            # KEY ASSERTION: chain_busy MUST remain True because task2 is still running!
            self.assertEqual(chain_active_count["trans1"], 1)
            self.assertTrue(chain_busy["trans1"])

            # Await task2 to completion
            await task2
            self.assertTrue(task2.done())
            # All tasks done -> chain_busy is now False
            self.assertEqual(chain_active_count["trans1"], 0)
            self.assertFalse(chain_busy["trans1"])

            # 2. Test stale interim suppression
            # Task 1 was interim and was superseded by final seg1.
            # Dispatched should only contain the final translation, NOT the interim one!
            self.assertEqual(len(dispatched), 1)
            self.assertEqual(dispatched[0]["status"], "final")
            self.assertEqual(dispatched[0]["id"], "seg1")

        asyncio.run(run_reference_count_and_suppression_test())

    def test_concurrency_lock_and_circuit_breaker_contracts(self):
        """Verify concurrency lock (R2) and rebuild circuit breaker (R3) in boot.sh and setup_once.sh."""
        # 1. Concurrency lock in setup_once.sh
        self.assertIn('LOCK_DIR="/workspace/.setup.lock"', self.setup_src)
        self.assertIn("acquire_setup_lock", self.setup_src)
        self.assertIn('mkdir "$LOCK_DIR"', self.setup_src)
        self.assertIn('trap \'rm -rf "$LOCK_DIR"\' EXIT INT TERM', self.setup_src)
        self.assertIn("Setup lock held by another process", self.setup_src)
        self.assertIn("Stale setup lock detected", self.setup_src)

        # 2. Concurrency lock check in boot.sh
        self.assertIn('/workspace/.setup.lock', self.boot_src)
        self.assertIn("Another pod is currently running setup on /workspace", self.boot_src)
        self.assertIn("Removing stale setup lock", self.boot_src)

        # 3. Circuit breaker in boot.sh
        self.assertIn("run_setup_once", self.boot_src)
        self.assertIn("/workspace/.setup_failures", self.boot_src)
        self.assertIn("setup_fatal.log", self.boot_src)
        self.assertIn("Halting pod to prevent infinite restart billing loop!", self.boot_src)
        self.assertIn("https://api.runpod.io/v2/pods/", self.boot_src)
        self.assertIn("sleep 86400", self.boot_src)
        self.assertIn("rm -f /workspace/.setup_failures", self.boot_src)

    def test_ollama_keep_alive_configuration_contract(self):
        """Verify Ollama keep_alive=-1 is configured across boot.sh, setup_once.sh, runpod_server.py, and core/translation.py."""
        # 1. boot.sh
        self.assertIn("export OLLAMA_KEEP_ALIVE=-1", self.boot_src)

        # 2. setup_once.sh
        self.assertIn("export OLLAMA_KEEP_ALIVE=-1", self.setup_src)

        # 3. runpod_server.py
        runpod_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        self.assertIn('os.environ.setdefault("OLLAMA_KEEP_ALIVE", "-1")', server_src)
        self.assertIn('"keep_alive": -1', server_src)
        self.assertRegex(server_src, r"client\.chat\([\s\S]*?keep_alive=-1")

        # 4. core/translation.py
        translation_path = os.path.join(self.project_root, "core", "translation.py")
        with open(translation_path, "r", encoding="utf-8") as f:
            trans_src = f.read()

        self.assertRegex(trans_src, r"client\.chat\([\s\S]*?keep_alive=-1")

    def test_boot_step1_does_not_gate_apt_on_ffmpeg(self):
        """Verify boot.sh Step [1/8] checks essential tools (curl, ps, zstd) but does not gate apt on ffmpeg."""
        step1_boot = re.search(r"=== \[1/8\].*?(?==== \[2/8\])", self.boot_src, re.DOTALL)
        self.assertIsNotNone(step1_boot, "boot.sh must contain step [1/8]")
        step1_boot_text = step1_boot.group(0)

        condition_match = re.search(r"if\s+(!\s+command\s+-v\s+[^;]+);\s+then", step1_boot_text)
        self.assertIsNotNone(condition_match, "boot.sh step [1/8] must have an essential tool condition check")
        condition_text = condition_match.group(1)
        self.assertIn("command -v curl", condition_text)
        self.assertIn("command -v ps", condition_text)
        self.assertIn("command -v zstd", condition_text)
        self.assertNotIn("command -v ffmpeg", condition_text, "boot.sh step [1/8] must NOT gate apt-get update on ffmpeg")

    def test_runpod_server_uvicorn_runs_app_object_not_string(self):
        """Verify runpod_server.py passes app object directly to uvicorn.run to prevent double-import VRAM OOM."""
        runpod_server_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_server_path, "r", encoding="utf-8") as f:
            server_src = f.read()

        # Must not pass "runpod_server:app" or 'runpod_server:app'
        self.assertNotIn('"runpod_server:app"', server_src)
        self.assertNotIn("'runpod_server:app'", server_src)
        # Must pass app object
        self.assertRegex(
            server_src,
            r"uvicorn\.run\(\s*app,",
            "runpod_server.py must pass app object directly to uvicorn.run to prevent duplicate Whisper instantiation",
        )

    def test_optie3a_nvme_pull_and_fallback_contract(self):
        """Verify Optie 3A: >=18GB NVMe disk guard, RUNPOD_MODEL_SOURCE toggle, parallel pull, per-model symlink fallback, and dynamic OLLAMA_USE_MMAP."""
        # 1. boot.sh checks
        self.assertIn('RUNPOD_MODEL_SOURCE="${RUNPOD_MODEL_SOURCE:-nvme_pull}"', self.boot_src)
        self.assertIn("df -BG --output=avail /root", self.boot_src)
        self.assertIn('[ "$FREE_ROOT_GB" -ge 18 ]', self.boot_src)
        self.assertIn("export HF_HUB_ENABLE_HF_TRANSFER=1", self.boot_src)
        self.assertIn('timeout 180 ollama pull "$TARGET_OLLAMA_MODEL" &', self.boot_src)
        self.assertIn("snapshot_download('Systran/faster-whisper-large-v3', local_dir='/root/models/faster-whisper-large-v3')", self.boot_src)
        self.assertIn("export OLLAMA_USE_MMAP=true", self.boot_src)
        self.assertIn("export OLLAMA_USE_MMAP=false", self.boot_src)
        self.assertIn("ln -sfn /workspace/models/faster-whisper-large-v3 /root/models/faster-whisper-large-v3", self.boot_src)
        self.assertIn("ln -sfn /workspace/models/ollama /root/.ollama/models", self.boot_src)
        # Strictly forbid copying multi-GB models from /workspace/models to /root via cp or Python
        self.assertNotIn("cp -r /workspace/models", self.boot_src)
        self.assertNotIn("cp -a /workspace/models", self.boot_src)
        self.assertNotIn("copyfileobj", self.boot_src)

        # 2. runpod_server.py checks
        runpod_server_path = os.path.join(self.project_root, "runpod_server.py")
        with open(runpod_server_path, "r", encoding="utf-8") as f:
            server_src = f.read()
        self.assertIn("def _resolve_ollama_use_mmap", server_src)
        self.assertIn("OLLAMA_USE_MMAP = _resolve_ollama_use_mmap()", server_src)
        self.assertIn('"use_mmap": OLLAMA_USE_MMAP', server_src)
        self.assertIn("concurrent.futures.ThreadPoolExecutor", server_src)


if __name__ == "__main__":
    unittest.main()




