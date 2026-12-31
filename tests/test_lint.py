"""Exercise the actual command line and the module-specific lint rules."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lint


def issues(text: str, path: str = "src/render/integrators/path/path.cpp"):
    return lint.scan(Path(path), text)


class OwnershipLint(unittest.TestCase):
    def test_scheduler_ownership(self):
        factory = "src/render/schedule/coro/scheduler_factory.h"
        for name in ("GraphWavefront", "Wavefront", "StateMachine", "Fused", "PersistentThreads"):
            code = f"using S = coro::{name}CoroScheduler<Args...>;"
            with self.subTest(name=name):
                self.assertEqual([x.rule for x in issues(code)], ["scheduler-factory"])
                self.assertFalse(issues(code, factory))
        self.assertEqual([x.rule for x in issues("S :: quote_device_memory (program, config)")],
                         ["scheduler-factory"])
        self.assertFalse(issues("scheduler::make_coro_scheduler<S>(device, program, config)"))
        self.assertFalse(issues("// FusedCoroScheduler\nWavefrontCoroSchedulerConfig config;"))
        self.assertFalse(issues('log("coro::WavefrontCoroScheduler");'))

    def test_coroutine_tasks(self):
        for code in ('$spawn {}', '$job("j")', '$jobs(i, 4)', 'dsl::spawn_()', 'dsl::job_("j", f)',
                     'group.job("j", f)', '$spawn_with_name("x")'):
            with self.subTest(code=code):
                self.assertEqual([x.rule for x in issues(code)], ["task-api"])
        for code in ('$await()', '$await("group")', 'dsl::await_("name")'):
            self.assertEqual([x.rule for x in issues(code)], ["task-group"])
        for code in ('$async()', '$async("")', 'dsl::async_("", f)', 'group.async("", f)'):
            self.assertEqual([x.rule for x in issues(code)], ["task-name"])
        for code in ('$await { $async("nee") { shade(); }; };',
                     'dsl::await_().async("x", work);',
                     'dsl::await_() % [&] { dsl::async_(luisa::format("shift_{}", i), work); };',
                     '// $spawn and $job()', 'log("$await()");'):
            self.assertFalse(issues(code))

    def test_per_path_work(self):
        for text in ("class Jobs : public coro::WavefrontCoroAuxiliaryWork {};",
                     "scheduler->register_auxiliary_work(shadows);", "service_aux_misses(scene);"):
            with self.subTest(text=text):
                self.assertEqual([x.rule for x in issues(text)], ["side-work"])
        bind = "wf->register_extension_handler (stream, make_filter());"
        self.assertEqual([x.rule for x in issues(bind)], ["stage-owner"])
        self.assertFalse(issues(bind, "src/render/schedule/coro/residency.h"))
        for text in ('// service_aux_misses(scene)', 'trace("register_extension_handler(");',
                     'scheduler::record_with_replay(scene, stages, max, stats, attempt, report);',
                     'stream << build_photon_grid().dispatch(count);'):
            self.assertFalse(issues(text))

    def test_identifiers_not_literals(self):
        sample = r'''#include <vendor/cycles_math.h>
// cycles_eval
/* luisa_backend
   #include <luisa/core/basic_types.h> */
const char *label = u8R"tag( "cycles.synthetic.foo" )tag";
auto escaped = "literal \" cycles_eval";
auto ch = '\'';
auto mask = 0xffff'ffffu;
float cycles_eval();
'''
        self.assertEqual([(x.line, x.column, x.rule) for x in issues(sample)],
                         [(9, 7, "owner-name")])

    def test_adapter_owns_external_names(self):
        path = "src/bridge/blender/import/scene.cpp"
        self.assertFalse(issues("namespace psycles::adapter::blender { int cycles_type; }", path))
        results = issues("namespace psycles::frontend_pbrt {}", path)
        self.assertEqual([x.rule for x in results], ["legacy-namespace"])
        self.assertIn("legacy-namespace", {x.rule for x in issues("namespace luisa_backend {}")})

    def test_private_tags_and_recorded_names(self):
        path = "src/compiler/graph/nodes.cpp"
        source = '// "cycles.synthetic.bad"\nauto t = "cycles.synthetic.output";'
        self.assertEqual([x.rule for x in issues(source, path)], ["lowered-node"])
        self.assertFalse(issues('auto t = lowered_node::output;', path))
        self.assertEqual([x.rule for x in issues('call.set_name("cycles.trace");')],
                         ["recording-name"])
        self.assertFalse(issues('/* set_name("cycles.trace"); */ call.set_name("integrate");'))

    def test_own_recorded_objects(self):
        for statement in [
            "static const auto f = device::record_once(shader);",
            "thread_local SafeNormalizeCallable f{};",
            "static luisa::compute::Callable<float(float)> f = make();",
            "static std::optional<MathCallable> cache;",
            "static auto f = std::make_unique<MathCallable>();",
            "static inline std::unordered_map<int, Material> cache;",
            'static const auto opt = std::getenv("VAR");',
            'static const bool cfg = []() { return getenv("VAR") != nullptr; }();',
        ]:
            with self.subTest(statement=statement):
                self.assertIn("recording-storage", [x.rule for x in issues(statement)])
        self.assertFalse(issues("static constexpr unsigned count = 7u;"))
        self.assertFalse(issues("static MathCallable make_shader();"))
        self.assertFalse(issues("auto f = device::record_once(shader);"))

    def test_device_headers(self):
        host = "include/psycles/core/transform.h"
        device = "include/psycles/core/device/transform.h"
        for line in ("#include <luisa/dsl/syntax.h>", '#include "device/pack.h"',
                     "#include <psycles/core/device/frame.h>", "using T = luisa :: float2;"):
            code = line + "\nvoid foo();"
            with self.subTest(line=line):
                self.assertIn("device-core", [x.rule for x in issues(code, host)])
                self.assertFalse(issues(code, device))
        self.assertEqual(issues("", "src/core/device/transform_device.cpp")[0].rule, "device-name")

    def test_forwarders(self):
        path = "include/psycles/render/sensors/camera.h"
        body = '#include "sensor.h"'
        for source in ("#pragma once\n" + body, "#ifndef H\n#define H\n" + body + "\n#endif // H",
                       '#include <psycles/render/sensors/sensor.h>\n// API'):
            with self.subTest(source=source):
                self.assertEqual([x.rule for x in issues(source, path)], ["forwarding-header"])
        self.assertFalse(issues(body + "\nstruct Sensor {};", path))

    def test_picker_and_command_line(self):
        with self.assertRaises(ValueError):
            lint.sources([Path("..")])
        with self.assertRaises(ValueError):
            lint.sources([Path("tests")])
        command = [sys.executable, "-B", str(ROOT / "tools/lint.py"), "--source-only", "--format", "json"]
        run = subprocess.run(command + ["include/psycles/core/math.h"], cwd=ROOT,
                             check=True, text=True, stdout=subprocess.PIPE)
        self.assertEqual(json.loads(run.stdout), {"files": 1, "findings": []})
        run = subprocess.run(command + ["--build", "."], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(run.returncode, 2)

    def test_shader_policy_tracks_translators_in_a_clean_tree(self):
        command = [sys.executable, "-B", str(ROOT / "tests/test_luisa_shader_performance_policy.py")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for parent in ("src", "include/psycles"):
                for owner in ("core", "platform", "render", "compiler"):
                    (root / parent / owner).mkdir(parents=True)
            math = Path("include/psycles/core/device/vector_math.h")
            (root / math).parent.mkdir()
            (root / math).write_bytes((ROOT / math).read_bytes())
            (root / "include/psycles/compiler/translator.h").touch()
            compiler = root / "src/compiler"
            (compiler / "translator.cpp").touch()
            for backend in ("direct", "svm", "osl"):
                (compiler / backend).mkdir()
                (compiler / backend / "translator.cpp").touch()
            subprocess.run([*command, directory], check=True, capture_output=True)
            for backend in ("svm", "osl"):
                path = compiler / backend / "translator.cpp"
                path.write_text("normalize_exact(value);", encoding="utf-8")
                result = subprocess.run([*command, directory], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(path.relative_to(root).as_posix(), result.stderr)
                path.write_text("", encoding="utf-8")

    def test_build_must_match_the_checkout(self):
        # The build cache must identify this worktree before CTest can run.
        from unittest.mock import patch
        with patch.object(lint, "run_check", return_value=[]) as check:
            findings = lint.project_checks(ROOT / "include", "Release")
        self.assertEqual([x.rule for x in findings], ["link-graph"])
        self.assertTrue(all(call.args[0] != "link-graph" for call in check.call_args_list))


if __name__ == "__main__":
    unittest.main()
