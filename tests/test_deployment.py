"""Static guards for the deployment files (no Docker needed)."""
import re
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent


def _dockerfile_instructions() -> list[str]:
    text = (_ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def _compose() -> dict:
    return yaml.safe_load((_ROOT / "docker-compose.yml").read_text())


def test_qdrant_healthcheck_uses_no_tool_missing_from_the_image():
    # qdrant/qdrant ships neither curl nor wget; a check using them never passes
    # and the API, which waits for service_healthy, never starts.
    command = " ".join(_compose()["services"]["qdrant"]["healthcheck"]["test"])
    assert not re.search(r"\b(curl|wget)\b", command)


def test_installing_runs_as_root_and_the_app_does_not():
    # The RAPIDS base image defaults to the unprivileged "rapids" user.
    instructions = _dockerfile_instructions()
    install = next(i for i, ln in enumerate(instructions) if "pip install" in ln)
    users_before = [ln for ln in instructions[:install] if ln.startswith("USER ")]
    assert users_before and users_before[-1] == "USER root"
    assert [ln for ln in instructions if ln.startswith("USER ")][-1] == "USER rapids"


def test_api_runs_a_single_worker_process():
    # The graph store and scheduler live in process memory. Extra workers each
    # hold a private copy, overwrite each other's files and repeat every job.
    command = next(ln for ln in _dockerfile_instructions() if ln.startswith("CMD ["))
    assert '"--workers", "1"' in command or "--workers" not in command


def test_an_open_dashboard_cannot_hold_up_a_stop():
    # The live event stream never ends by itself, so without a limit Docker
    # kills the app after 10 s and the final save of the graph is lost.
    command = next(ln for ln in _dockerfile_instructions() if ln.startswith("CMD ["))
    seconds = re.search(r'"--timeout-graceful-shutdown", "(\d+)"', command)
    assert seconds and 0 < int(seconds.group(1)) < 10


def test_search_text_is_not_printed_to_the_container_log():
    # The server's own request lines hold the whole query, unmasked.
    command = next(ln for ln in _dockerfile_instructions() if ln.startswith("CMD ["))
    assert '"--no-access-log"' in command


def test_the_unprivileged_user_owns_the_app_directory():
    # Graph files, logs and sources.json are written under /app at runtime.
    assert any("chown -R rapids:conda /app" in ln for ln in _dockerfile_instructions())


def test_every_model_in_the_triton_repository_can_be_installed():
    # tritonserver exits at startup if any model directory has no model, so only
    # models that scripts/download_model.py installs may live there.
    served = {p.name for p in (_ROOT / "triton" / "models").iterdir() if p.is_dir()}
    assert served == {"embedding"}


def test_documented_overrides_reach_the_api_container():
    # Compose passes .env values through only where the service asks for them.
    # An empty NEURALFORGE_ALLOWED_HOSTS would refuse every request, so each
    # default here matches the one in forge/config.py.
    env = _compose()["services"]["neuralforge"]["environment"]
    defaults = {
        "GUARDRAILS_ENABLED": "true",
        "GUARDRAILS_TOPIC": "",
        "NIM_MODEL": "meta/llama-3.1-8b-instruct",
        "NIM_TIMEOUT": "120",
        "RETRIEVAL_MIN_SCORE": "0.45",
        "DISCOVERY_MIN_SIMILARITY": "0.65",
        "NEURALFORGE_ALLOWED_HOSTS": "localhost,127.0.0.1,::1",
    }
    assert {name: env.get(name) for name in defaults} == {
        name: f"${{{name}:-{value}}}" for name, value in defaults.items()
    }


def test_compose_project_has_its_own_name():
    # Without "name:", compose uses the folder name, "neuralforge". Another
    # stack on the same host can use that name too, and then "down -v" here
    # deletes its volumes.
    assert _compose().get("name") not in (None, "neuralforge")


def test_the_nim_image_has_its_own_setting():
    # One setting used to pick the NIM container image and also name the model
    # the app asks for, so no single value suited both.
    assert _compose()["services"]["nim-llm"]["image"].startswith("${NIM_IMAGE:-nvcr.io/")


def test_env_example_sets_an_image_and_a_model_name():
    lines = (_ROOT / ".env.example").read_text().splitlines()
    values = dict(ln.split("=", 1) for ln in lines if ln and not ln.startswith("#"))
    assert values.get("NIM_IMAGE", "").startswith("nvcr.io/")
    assert values.get("NIM_MODEL") == "meta/llama-3.1-8b-instruct"


def _services_ports():
    return [port for service in _compose()["services"].values()
            for port in service.get("ports", [])]


def test_every_published_port_can_be_moved():
    # A shared GPU host often has something on 8000 or 6333 already.
    for port in _services_ports():
        assert re.search(r":\$\{\w+:-\d+\}:\d+$", port), port


def test_the_default_ports_are_unchanged():
    assert [re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", port) for port in _services_ports()] == [
        f"127.0.0.1:{host}:{inside}" for host, inside in
        ((8090, 8090), (8000, 8000), (8001, 8000), (8002, 8001), (8003, 8002),
         (6333, 6333), (6334, 6334))
    ]


def test_the_rapids_base_image_can_be_changed():
    instructions = _dockerfile_instructions()
    arg = next((ln for ln in instructions if ln.startswith("ARG RAPIDS_IMAGE=")), None)
    assert arg and instructions.index(arg) < instructions.index("FROM ${RAPIDS_IMAGE}")
    build = _compose()["services"]["neuralforge"]["build"]
    assert build["args"]["RAPIDS_IMAGE"] == f"${{RAPIDS_IMAGE:-{arg.split('=', 1)[1]}}}"


def test_the_triton_model_set_can_be_changed():
    # A CPU copy from download_model.py --cpu can stand in if the GPU model
    # will not load.
    volumes = _compose()["services"]["triton-embed"]["volumes"]
    assert "${TRITON_MODEL_REPO:-./triton/models}:/models" in volumes


def test_every_documented_app_setting_reaches_the_container():
    # Compose ignores a .env value unless the service asks for it.
    defaults = dict(re.findall(r'environ\.get\(\s*"([A-Z0-9_]+)",\s*"([^"]*)"\)',
                               (_ROOT / "forge" / "config.py").read_text()))
    documented = re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=",
                            (_ROOT / ".env.example").read_text(), re.M)
    environment = _compose()["services"]["neuralforge"]["environment"]
    wanted = {name: f"${{{name}:-{defaults[name]}}}" for name in documented if name in defaults}
    assert {name: environment.get(name) for name in wanted} == wanted


def test_every_clean_up_setting_is_documented_and_reaches_the_container():
    names = set(re.findall(r'"(CLEANUP_[A-Z_]+)"', (_ROOT / "forge" / "config.py").read_text()))
    documented = set(re.findall(r"^# (CLEANUP_[A-Z_]+)=", (_ROOT / ".env.example").read_text(), re.M))
    environment = _compose()["services"]["neuralforge"]["environment"]

    assert len(names) == 6 and documented == names
    for name in names:
        assert re.fullmatch(rf"\$\{{{name}:-[^}}]*\}}", environment[name])


def test_the_clean_up_defaults_are_the_same_in_compose_and_in_the_app():
    environment = _compose()["services"]["neuralforge"]["environment"]
    default = {name: value.partition(":-")[2][:-1]
               for name, value in environment.items() if name.startswith("CLEANUP_")}

    assert default == {"CLEANUP_DAY": "sun", "CLEANUP_AUTO": "", "CLEANUP_WAIT_DAYS": "30",
                       "CLEANUP_QUESTIONS": "", "CLEANUP_TRUSTED": "", "CLEANUP_MODEL_CHECKS": "200"}


def test_compose_passes_the_pdf_limits_to_the_app():
    environment = _compose()["services"]["neuralforge"]["environment"]

    assert environment["PDF_TIMEOUT_SECONDS"] == "${PDF_TIMEOUT_SECONDS:-120}"
    assert environment["PDF_MAX_MEMORY_MB"] == "${PDF_MAX_MEMORY_MB:-4096}"


def test_the_triton_image_can_be_changed_for_newer_gpus():
    # The 24.12 default is slow to start on GPUs newer than it, as on the DGX Spark.
    image = _compose()["services"]["triton-embed"]["image"]

    assert image == "${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.12-py3}"


def test_the_embedding_model_does_not_use_tensorrt():
    # TensorRT builds an engine for every new input length, and the app's
    # batches vary. On the DGX Spark each build held about 2 GB.
    config = (_ROOT / "triton" / "models" / "embedding" / "config.pbtxt").read_text()
    body = "\n".join(line for line in config.splitlines() if not line.startswith("#"))

    assert "tensorrt" not in body
    assert "kind: KIND_GPU" in body


def test_the_embedding_model_gives_gpu_memory_back():
    # ONNX Runtime keeps whatever its memory arena has grown to. On the DGX
    # Spark, whose GPU shares the machine's memory, that passed 4 GB.
    config = (_ROOT / "triton" / "models" / "embedding" / "config.pbtxt").read_text()
    settings = dict(re.findall(
        r'^parameters \{ key: "([^"]+)" value: \{ string_value: "([^"]+)" \} \}$', config, re.M))

    assert settings == {
        "memory.enable_memory_arena_shrinkage": "gpu:0",
        "arena_extend_strategy": "1",  # grow by what is asked for
        "enable_mem_pattern": "0",  # input shapes vary from batch to batch
    }
    # "gpu:0" names one device, so the model must not run on any other.
    assert re.search(r"kind: KIND_GPU\s+gpus: \[0\]", config)


def test_compose_passes_the_chat_template_settings_to_the_app():
    environment = _compose()["services"]["neuralforge"]["environment"]

    assert environment["NIM_CHAT_TEMPLATE_KWARGS"] == "${NIM_CHAT_TEMPLATE_KWARGS:-}"


def test_the_nim_key_is_optional():
    # The default image and its model download without an NGC key, so an unset
    # key must not be required and the example file must not ship a fake one.
    environment = _compose()["services"]["nim-llm"]["environment"]
    assert environment["NGC_API_KEY"] == "${NGC_API_KEY:-}"
    assert not re.search(r"^NGC_API_KEY=", (_ROOT / ".env.example").read_text(), re.M)


def test_nim_memory_share_can_be_set_and_is_otherwise_left_alone():
    # A null value is passed only when .env or the shell sets it; an empty
    # string would reach the NIM as a setting.
    environment = _compose()["services"]["nim-llm"]["environment"]
    assert "NIM_KVCACHE_PERCENT" in environment
    assert environment["NIM_KVCACHE_PERCENT"] is None


def test_the_default_nim_image_is_the_tested_version():
    default = "nvcr.io/nim/meta/llama-3.1-8b-instruct:2.2.0"
    assert _compose()["services"]["nim-llm"]["image"] == f"${{NIM_IMAGE:-{default}}}"
    assert f"\nNIM_IMAGE={default}\n" in (_ROOT / ".env.example").read_text()


@pytest.mark.parametrize("name", ["docker-compose.yml", "docker-compose.local.yml"])
def test_every_image_names_a_version(name):
    # "latest" can change under a running deployment: a rebuild months later
    # would start a different database over the same stored data.
    services = yaml.safe_load((_ROOT / name).read_text())["services"]
    images = [service["image"] for service in services.values() if "image" in service]
    assert images
    for image in images:
        default = re.sub(r"^\$\{\w+:-(.*)\}$", r"\1", image)
        tag = default.rsplit("/", 1)[-1].partition(":")[2]
        assert re.match(r"v?\d+\.\d+", tag), image


def test_the_api_waits_until_the_embedding_model_is_loaded():
    # Triton answers its port before the model is ready; uploads then fail.
    services = _compose()["services"]
    assert "/v2/health/ready" in " ".join(services["triton-embed"]["healthcheck"]["test"])
    assert all(
        waits["condition"] == "service_healthy"
        for waits in services["neuralforge"]["depends_on"].values()
    )


def test_both_compose_files_run_the_same_qdrant():
    images = {
        yaml.safe_load((_ROOT / name).read_text())["services"]["qdrant"]["image"]
        for name in ("docker-compose.yml", "docker-compose.local.yml")
    }
    assert len(images) == 1
