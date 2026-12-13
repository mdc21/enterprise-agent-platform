"""Schema-validated Fixer Tooling (Core Platform Tools + Extensible Domain Plugin Tools).

Enforces Tech Spec Section 3.D:
- The Fixer Agent cannot write arbitrary Python code.
- It may only call typed, schema-validated patch tools enforcing token-length caps
  and YAML/Pydantic validation before saving vN+1.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from eval_framework.schemas import AgentBundle, FewShotExample, PatchAction


class PatchValidationError(ValueError):
    """Raised when a Fixer patch violates schema, token cap, or safety constraints."""


def estimate_token_count(text: str) -> int:
    """Conservative whitespace/character token estimator (~4 chars per token)."""
    if not text:
        return 0
    return max(len(text.split()), (len(text) + 3) // 4)


# ---------------------------------------------------------------------------
# Core Platform Tool Schemas (All Agents)
# ---------------------------------------------------------------------------


class EditPromptSectionArgs(BaseModel):
    prompt_file: str = Field(default="system.md", description="Markdown file under prompts/")
    section: str = Field(min_length=1, description="Level-2 heading name (without '## ')")
    content: str = Field(min_length=1, description="New Markdown body for the section")


class AddFewShotExampleArgs(BaseModel):
    input: str = Field(min_length=1, description="Representative user input / task")
    ideal_trajectory: dict[str, Any] | str = Field(
        description="Expected grounded reasoning/tool trajectory or gold response"
    )
    notes: str = Field(default="", description="Brief rationale for this example")


class UpdateToolDescriptionArgs(BaseModel):
    tool_name: str = Field(min_length=1, description="Registered tool name in manifest.tool_schemas")
    schema_desc: str = Field(min_length=1, max_length=1200, description="Updated tool description")


# ---------------------------------------------------------------------------
# Tool Descriptor & Registry
# ---------------------------------------------------------------------------


class FixerToolSpec:
    """Registered schema-validated patch tool callable by the Fixer Agent."""

    def __init__(
        self,
        *,
        name: str,
        tier: str,  # "core" or "domain_plugin"
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[AgentBundle, BaseModel], tuple[AgentBundle, str]],
    ) -> None:
        self.name = name
        self.tier = tier
        self.description = description
        self.args_model = args_model
        self.handler = handler

    def schema_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }


def _apply_edit_prompt_section(
    bundle: AgentBundle,
    args: BaseModel,
) -> tuple[AgentBundle, str]:
    assert isinstance(args, EditPromptSectionArgs)
    if "/" in args.prompt_file or "\\" in args.prompt_file or not args.prompt_file.endswith(".md"):
        raise PatchValidationError(
            f"Invalid prompt_file '{args.prompt_file}': must be a .md filename in prompts/."
        )

    existing = bundle.prompts.get(args.prompt_file, "")
    heading = f"## {args.section.strip()}"
    pattern = re.compile(
        rf"(?ms)^{re.escape(heading)}\s*\n.*?(?=^##\s+|\Z)",
    )
    replacement_block = f"{heading}\n{args.content.strip()}\n"

    if pattern.search(existing):
        updated_text = pattern.sub(replacement_block, existing, count=1).strip()
        action_verb = "Replaced"
    else:
        updated_text = f"{existing.rstrip()}\n\n{replacement_block}".strip()
        action_verb = "Appended"

    # Enforce strict prompt token cap from manifest
    total_tokens = sum(
        estimate_token_count(updated_text if fname == args.prompt_file else text)
        for fname, text in {**bundle.prompts, args.prompt_file: updated_text}.items()
    )
    max_tokens = bundle.manifest.prompt_max_tokens
    if total_tokens > max_tokens:
        raise PatchValidationError(
            f"Prompt token cap exceeded: {total_tokens} estimated tokens > limit {max_tokens}."
        )

    new_prompts = dict(bundle.prompts)
    new_prompts[args.prompt_file] = updated_text
    updated_bundle = bundle.model_copy(update={"prompts": new_prompts})
    return (
        updated_bundle,
        (
            f"{action_verb} section '{args.section}' in prompts/{args.prompt_file} "
            f"(total prompt tokens ≈ {total_tokens}/{max_tokens})."
        ),
    )


def _apply_add_few_shot_example(
    bundle: AgentBundle,
    args: BaseModel,
) -> tuple[AgentBundle, str]:
    assert isinstance(args, AddFewShotExampleArgs)
    max_examples = 12
    if len(bundle.few_shots) >= max_examples:
        raise PatchValidationError(
            f"Few-shot example cap reached ({max_examples}). Remove outdated examples first."
        )
    if any(fs.input.strip().lower() == args.input.strip().lower() for fs in bundle.few_shots):
        raise PatchValidationError("Duplicate few-shot example input already exists in bundle.")

    new_fs = FewShotExample(
        input=args.input.strip(),
        ideal_trajectory=args.ideal_trajectory,
        notes=args.notes.strip(),
    )
    updated_bundle = bundle.model_copy(update={"few_shots": [*bundle.few_shots, new_fs]})
    return (
        updated_bundle,
        f"Added few-shot example '{new_fs.id}' for input '{new_fs.input[:60]}'.",
    )


def _apply_update_tool_description(
    bundle: AgentBundle,
    args: BaseModel,
) -> tuple[AgentBundle, str]:
    assert isinstance(args, UpdateToolDescriptionArgs)
    if args.tool_name not in bundle.manifest.tool_schemas:
        raise PatchValidationError(
            f"Unknown tool '{args.tool_name}' in manifest.tool_schemas. "
            f"Available: {sorted(bundle.manifest.tool_schemas.keys())}"
        )

    new_schemas = {k: dict(v) for k, v in bundle.manifest.tool_schemas.items()}
    new_schemas[args.tool_name]["description"] = args.schema_desc.strip()
    new_manifest = bundle.manifest.model_copy(update={"tool_schemas": new_schemas})
    updated_bundle = bundle.model_copy(update={"manifest": new_manifest})
    return (
        updated_bundle,
        f"Updated tool description for '{args.tool_name}' in manifest.yaml.",
    )


class FixerToolRegistry:
    """Two-tier registry: Core Platform Tools + Domain Plugin Tools."""

    def __init__(self, *, register_core_tools: bool = True) -> None:
        self._tools: dict[str, FixerToolSpec] = {}
        if register_core_tools:
            self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            FixerToolSpec(
                name="edit_prompt_section",
                tier="core",
                description=(
                    "Edit or append a named Markdown '## <section>' in prompts/<prompt_file>, "
                    "enforcing the bundle's strict prompt token cap."
                ),
                args_model=EditPromptSectionArgs,
                handler=_apply_edit_prompt_section,
            )
        )
        self.register(
            FixerToolSpec(
                name="add_few_shot_example",
                tier="core",
                description="Add a validated input + ideal_trajectory example to prompts/few_shots.json.",
                args_model=AddFewShotExampleArgs,
                handler=_apply_add_few_shot_example,
            )
        )
        self.register(
            FixerToolSpec(
                name="update_tool_description",
                tier="core",
                description="Clarify an existing tool's description in manifest.yaml tool_schemas.",
                args_model=UpdateToolDescriptionArgs,
                handler=_apply_update_tool_description,
            )
        )

    def register(self, spec: FixerToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_schemas(self) -> list[dict[str, Any]]:
        return [spec.schema_summary() for spec in self._tools.values()]

    def apply_patch(
        self,
        bundle: AgentBundle,
        patch: PatchAction,
    ) -> tuple[AgentBundle, PatchAction]:
        """Validate patch arguments strictly against tool schema and apply onto AgentBundle."""
        spec = self._tools.get(patch.tool_name)
        if spec is None:
            raise PatchValidationError(
                f"Fixer attempted disallowed or unregistered tool '{patch.tool_name}'. "
                f"Allowed tools: {sorted(self._tools.keys())}"
            )
        try:
            validated_args = spec.args_model.model_validate(patch.arguments)
        except Exception as exc:
            raise PatchValidationError(
                f"Schema validation failed for tool '{patch.tool_name}': {exc}"
            ) from exc

        updated_bundle, summary = spec.handler(bundle, validated_args)
        applied_patch = patch.model_copy(
            update={
                "arguments": validated_args.model_dump(mode="json", exclude_none=True),
                "applied": True,
                "summary": summary,
            }
        )
        return updated_bundle, applied_patch
