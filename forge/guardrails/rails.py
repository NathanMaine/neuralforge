"""NeMo Guardrails integration -- library mode.

Input rails mask personal data and ask the model to judge instruction
overrides (and, with ``GUARDRAILS_TOPIC`` set, off-topic questions).  The
output rail cautions about experts the knowledge graph does not contain.
Without *nemoguardrails* installed the engine is disabled.  Once enabled, a
rail that cannot run fails the request rather than letting it through.
"""
import logging
import os

import forge.config as config
from forge.core.errors import BackendUnavailable
from forge.guardrails import actions

logger = logging.getLogger(__name__)

# NeMo's log lines quote the messages it checks. Set a level on "nemoguardrails"
# before this module is imported to see them.
_nemo_logger = logging.getLogger("nemoguardrails")
if _nemo_logger.level == logging.NOTSET:
    _nemo_logger.setLevel(logging.CRITICAL)

# Below the input check prompt's max_length in config.yml, leaving room for the prompt.
MAX_INPUT_CHARS = 15000

# NeMo reports usage to NVIDIA unless told not to. Set before it is imported.
os.environ.setdefault("NEMO_GUARDRAILS_NO_USAGE_STATS", "1")

# NeMo Guardrails may not be installed in dev/test environments
try:
    import nemoguardrails  # type: ignore[import-untyped]  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "nemoguardrails":
        raise
    HAS_GUARDRAILS = False
    logger.warning("NeMo Guardrails not installed -- running without safety rails")
else:
    # A version without these fails loudly rather than running unguarded.
    from nemoguardrails import RailsConfig, LLMRails  # type: ignore[import-untyped]
    from nemoguardrails.rails.llm.options import RailStatus, RailType

    HAS_GUARDRAILS = True


class GuardrailsEngine:
    """Wrapper around NeMo Guardrails with passthrough fallback.

    When *nemoguardrails* is not installed the engine is disabled and all
    checks return ``allowed=True`` with the original content unchanged.
    A broken configuration raises at startup.

    Args:
        config_dir: Path to the NeMo Guardrails config directory.
                    Defaults to :data:`forge.config.GUARDRAILS_CONFIG_DIR`.
    """

    def __init__(self, config_dir: str | None = None):
        self.enabled = HAS_GUARDRAILS and config.GUARDRAILS_ENABLED
        self._rails = None
        self.masks_pii = False
        self._config_dir = config_dir or config.GUARDRAILS_CONFIG_DIR

        if self.enabled:
            rails_config = RailsConfig.from_path(self._config_dir)
            self.masks_pii = "mask pii input" in rails_config.rails.input.flows
            judge = rails_config.models[0]
            judge.model = config.NIM_MODEL
            judge.parameters = {"base_url": f"{config.NIM_URL}/v1", "api_key": "not-needed"}
            if config.NIM_CHAT_TEMPLATE_KWARGS:  # sent with each request to the judge
                judge.parameters["chat_template_kwargs"] = config.NIM_CHAT_TEMPLATE_KWARGS
            self._rails = LLMRails(rails_config)
            self._rails.register_action(actions.mask_pii, "mask_pii")
            self._rails.register_action(actions.find_unknown_experts, "find_unknown_experts")
            self._rails.register_action(
                actions.append_attribution_warning, "append_attribution_warning"
            )
            self._rails.register_prompt_context("topic", config.GUARDRAILS_TOPIC)

    async def _check(self, messages: list[dict], rail_type):
        assert self._rails is not None  # callers check this first
        try:
            return await self._rails.check_async(messages, rail_types=[rail_type])
        except Exception as exc:
            # The message may quote the text being checked, so log only the type.
            logger.error("%s rails could not run: %s", rail_type.value, type(exc).__name__)
            raise BackendUnavailable("guardrails") from exc

    # ------------------------------------------------------------------
    # Input rails
    # ------------------------------------------------------------------

    async def check_input(self, query: str) -> dict:
        """Mask personal data and judge the query.

        Returns
        -------
        dict
            ``{allowed: bool, reason: str | None, scrubbed_query: str}``

        Raises
        ------
        BackendUnavailable
            If the rails cannot run.
        """
        if not self.enabled or self._rails is None:
            return {"allowed": True, "reason": None, "scrubbed_query": query}

        if len(query) > MAX_INPUT_CHARS:
            actions.log_rail_decision_sync("input", False, "message too long to check")
            return {
                "allowed": False,
                "reason": f"Message is too long for the input check (limit {MAX_INPUT_CHARS} characters)",
                "scrubbed_query": query,
            }

        result = await self._check([{"role": "user", "content": query}], RailType.INPUT)
        if result.status == RailStatus.BLOCKED:
            actions.log_rail_decision_sync("input", False, str(result.rail))
            return {
                "allowed": False,
                "reason": f"Blocked by the '{result.rail}' rail",
                "scrubbed_query": query,
            }
        scrubbed = result.content if result.status == RailStatus.MODIFIED else query
        return {"allowed": True, "reason": None, "scrubbed_query": scrubbed}

    # ------------------------------------------------------------------
    # Output rails
    # ------------------------------------------------------------------

    async def check_output(
        self, query: str, response: str, context: dict | None = None
    ) -> dict:
        """Check the model's answer before it is returned.

        Returns
        -------
        dict
            ``{allowed: bool, response: str, provenance: dict}``

        Raises
        ------
        BackendUnavailable
            If the rails cannot run.
        """
        if not self.enabled or self._rails is None:
            return {"allowed": True, "response": response, "provenance": {}}

        messages = [
            {"role": "user", "content": query},
            {"role": "assistant", "content": response},
        ]
        result = await self._check(messages, RailType.OUTPUT)
        if result.status == RailStatus.BLOCKED:
            actions.log_rail_decision_sync("output", False, str(result.rail))
            return {"allowed": False, "response": response, "provenance": {}}
        final = result.content if result.status == RailStatus.MODIFIED else response
        return {"allowed": True, "response": final, "provenance": {}}

    # ------------------------------------------------------------------
    # Full guarded pipeline
    # ------------------------------------------------------------------

    async def guarded_generate(
        self,
        query: str,
        context: dict | None = None,
        generate_fn=None,
    ) -> dict:
        """Full guarded generation: input rails -> generate -> output rails.

        Parameters
        ----------
        query:
            The user query.
        context:
            Optional retrieval context dict.
        generate_fn:
            Async callable ``(query, context) -> str`` for the actual LLM
            generation.  When *None*, returns the query echo (useful for
            testing the rail pipeline in isolation).

        Returns
        -------
        dict
            ``{response: str, input_check: dict, output_check: dict}``
        """
        # 1. Input rails
        input_check = await self.check_input(query)
        if not input_check["allowed"]:
            return {
                "response": f"[BLOCKED] {input_check['reason']}",
                "input_check": input_check,
                "output_check": {},
            }

        effective_query = input_check["scrubbed_query"]

        # 2. Generate
        if generate_fn is not None:
            response = await generate_fn(effective_query, context or {})
        else:
            response = effective_query  # echo for testing

        # 3. Output rails
        output_check = await self.check_output(effective_query, response, context)

        return {
            "response": output_check["response"],
            "input_check": input_check,
            "output_check": output_check,
        }
