import type { ExtensionContext, AgentToolResult } from "@earendil-works/pi-coding-agent";
import type { Api, Model, ModelThinkingLevel } from "@earendil-works/pi-ai";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { getProviderKind } from "./api.ts";

// --- Model Selection ---

// Pi's extension loader cannot import model-schema; keep this list exhaustive instead.
const THINKING_LEVELS = {
    off: true, minimal: true, low: true, medium: true, high: true, xhigh: true, max: true,
} satisfies Record<ModelThinkingLevel, true>;

function isWebSearchThinkingLevel(value: unknown): value is ModelThinkingLevel {
    return typeof value === "string" && Object.hasOwn(THINKING_LEVELS, value);
}

const SUPPORTED_PROVIDERS = ["deepseek", "google-generative-ai", "antigravity", "xai", "openai-responses", "azure-openai-responses", "openai-codex-responses", "anthropic-messages", "ollama"];

/** Per-provider search model: the lighter model to use when the conversation is on that provider. */
type SearchModelEntry = { modelId: string; thinkingLevel?: ModelThinkingLevel };
type SearchModels = Record<string, SearchModelEntry>;

type WebSearchModelConfig =
    | { status: "missing"; path: string; }
    | { status: "configured"; path: string; provider: string; modelId: string; preferCurrentModel: boolean; thinkingLevel?: ModelThinkingLevel; searchModels?: SearchModels; }
    | { status: "per_provider"; path: string; searchModels: SearchModels; }
    | { status: "invalid"; path: string; error: string; };

function parseSearchModels(value: unknown): { ok: true; searchModels?: SearchModels } | { ok: false; error: string } {
    if (value === undefined) return { ok: true };
    if (!value || typeof value !== "object" || Array.isArray(value)) {
        return { ok: false, error: 'Invalid searchModels: expected an object like {"anthropic": "claude-sonnet-5-6"}' };
    }
    const searchModels: SearchModels = {};
    for (const [provider, entry] of Object.entries(value)) {
        if (typeof entry === "string" && entry.trim() !== "") {
            searchModels[provider] = { modelId: entry.trim() };
            continue;
        }
        const modelId = (entry as any)?.model ?? (entry as any)?.modelId;
        const thinking = (entry as any)?.thinking;
        if (typeof modelId !== "string" || modelId.trim() === "") {
            return { ok: false, error: `Invalid searchModels.${provider}: use a model id string or {"model": "...", "thinking": "low"}` };
        }
        if (thinking !== undefined && !isWebSearchThinkingLevel(thinking)) {
            return { ok: false, error: `Invalid searchModels.${provider}.thinking: ${JSON.stringify(thinking)}. Use one of: ${Object.keys(THINKING_LEVELS).join(", ")}` };
        }
        searchModels[provider] = { modelId: modelId.trim(), thinkingLevel: thinking };
    }
    return { ok: true, searchModels };
}

function isSupportedSearchModel(model: Model<Api> | undefined): model is Model<Api> {
    if (!model) return false;
    return getProviderKind(model) !== "unsupported";
}

function describeModel(model: Model<Api>): string {
    return `${model.id} (${model.provider}/${model.api})`;
}

function getWebSearchConfigPath(): string {
    return process.env.PI_WEB_SEARCH_CONFIG || join(getAgentDir(), "web-search.json");
}

function readWebSearchModelConfig(): WebSearchModelConfig {
    const path = getWebSearchConfigPath();
    let raw: string;
    try {
        raw = readFileSync(path, "utf8");
    } catch (error: any) {
        if (error?.code === "ENOENT") return { status: "missing", path };
        return { status: "invalid", path, error: error?.message || String(error) };
    }

    let parsed: any;
    try {
        parsed = JSON.parse(raw);
    } catch (error: any) {
        return { status: "invalid", path, error: `Invalid JSON: ${error?.message || String(error)}` };
    }

    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return { status: "invalid", path, error: "Expected a JSON object with provider and model fields" };
    }

    const searchModels = parseSearchModels(parsed.searchModels);
    if (!searchModels.ok) return { status: "invalid", path, error: searchModels.error };

    const provider = parsed.provider;
    const modelId = parsed.model ?? parsed.modelId;
    // searchModels alone is a complete config: no pinned provider/model needed.
    if (provider === undefined && modelId === undefined && searchModels.searchModels) {
        return { status: "per_provider", path, searchModels: searchModels.searchModels };
    }
    if (typeof provider !== "string" || provider.trim() === "") {
        return { status: "invalid", path, error: "Missing required string field: provider" };
    }
    if (typeof modelId !== "string" || modelId.trim() === "") {
        return { status: "invalid", path, error: "Missing required string field: model" };
    }

    const thinkingLevel: unknown = parsed.thinking;
    if (thinkingLevel !== undefined && !isWebSearchThinkingLevel(thinkingLevel)) {
        return { status: "invalid", path, error: `Invalid thinking level: ${JSON.stringify(thinkingLevel)}. Use one of: ${Object.keys(THINKING_LEVELS).join(", ")}` };
    }

    const preferCurrentModel: unknown = parsed.preferCurrentModel;
    if (preferCurrentModel !== undefined && typeof preferCurrentModel !== "boolean") {
        return { status: "invalid", path, error: `Invalid preferCurrentModel: ${JSON.stringify(preferCurrentModel)}. Use true or false (default false).` };
    }

    return { status: "configured", path, provider: provider.trim(), modelId: modelId.trim(), preferCurrentModel: preferCurrentModel === true, thinkingLevel, searchModels: searchModels.searchModels };
}

/**
 * The lighter search model configured for the conversation model's provider, if any.
 * Returns undefined when searchModels has no entry for that provider.
 */
function resolvePerProviderModel(
    ctx: ExtensionContext,
    config: WebSearchModelConfig,
): WebSearchModelResolution | undefined {
    const searchModels = config.status === "configured" || config.status === "per_provider" ? config.searchModels : undefined;
    const provider = ctx.model?.provider;
    // An entry for a provider also covers its accounts (anthropic → anthropic-work), as added by
    // account extensions that copy a provider under "<provider>-<name>". The exact ID wins.
    const key = provider && searchModels
        ? (searchModels[provider] ? provider : Object.keys(searchModels).filter((k) => provider.startsWith(`${k}-`)).sort((a, b) => b.length - a.length)[0])
        : undefined;
    const entry = key ? searchModels?.[key] : undefined;
    if (!provider || !entry) return undefined;
    const model = ctx.modelRegistry.find(provider, entry.modelId);
    if (!model) {
        return { status: "configured_model_not_found", path: config.path, provider, modelId: entry.modelId };
    }
    if (!isSupportedSearchModel(model)) {
        return { status: "configured_model_unsupported", path: config.path, model };
    }
    return { status: "ok", model, thinkingLevel: entry.thinkingLevel };
}

/**
 * Model for url_context: the per-provider search model when configured, else the
 * conversation model. The pinned provider/model only applies to web_search.
 */
export async function getUrlContextModel(ctx: ExtensionContext): Promise<Model<Api> | undefined> {
    const resolved = resolvePerProviderModel(ctx, readWebSearchModelConfig());
    if (resolved?.status === "ok") return resolved.model;
    return getModel(ctx);
}

export async function getModel(ctx: ExtensionContext): Promise<Model<Api> | undefined> {
    // Only use the currently selected model. Do not silently fall back to another
    // configured model, because that can surprise users with unexpected API costs.
    return isSupportedSearchModel(ctx.model) ? ctx.model : undefined;
}

export async function getWebSearchModel(ctx: ExtensionContext): Promise<Model<Api> | undefined> {
    const config = readWebSearchModelConfig();
    if (config.status === "invalid") return undefined;

    const perProvider = resolvePerProviderModel(ctx, config);
    if (perProvider) return perProvider.status === "ok" ? perProvider.model : undefined;

    if (config.status === "configured") {
        // preferCurrentModel keeps a conversation model that has native search on
        // its own provider tools and uses the configured model only when it has
        // none, such as a chat/completions-only model. Default false pins every search.
        if (config.preferCurrentModel) {
            const current = await getModel(ctx);
            if (current) return current;
        }
        const model = ctx.modelRegistry.find(config.provider, config.modelId);
        return isSupportedSearchModel(model) ? model : undefined;
    }

    return getModel(ctx);
}

// Why getWebSearchModel returned no usable model, for error reporting.
type WebSearchModelResolution =
    | { status: "ok"; model: Model<Api>; thinkingLevel?: ModelThinkingLevel }
    | { status: "invalid_config"; path: string; error: string }
    | { status: "configured_model_not_found"; path: string; provider: string; modelId: string }
    | { status: "configured_model_unsupported"; path: string; model: Model<Api> }
    | { status: "current_model_unsupported" };

export async function resolveWebSearchModel(ctx: ExtensionContext): Promise<WebSearchModelResolution> {
    const config = readWebSearchModelConfig();
    if (config.status === "invalid") {
        return { status: "invalid_config", path: config.path, error: config.error };
    }

    // A lighter model for the current provider wins over everything else.
    const perProvider = resolvePerProviderModel(ctx, config);
    if (perProvider) return perProvider;

    if (config.status === "configured") {
        if (config.preferCurrentModel) {
            const current = await getModel(ctx);
            if (current) return { status: "ok", model: current };
        }
        const model = ctx.modelRegistry.find(config.provider, config.modelId);
        if (!model) {
            return { status: "configured_model_not_found", path: config.path, provider: config.provider, modelId: config.modelId };
        }
        if (!isSupportedSearchModel(model)) {
            return { status: "configured_model_unsupported", path: config.path, model };
        }
        return { status: "ok", model, thinkingLevel: config.thinkingLevel };
    }

    const model = await getModel(ctx);
    return model ? { status: "ok", model } : { status: "current_model_unsupported" };
}

// --- Error Results ---

export function webSearchModelError(ctx: ExtensionContext, resolution: Exclude<WebSearchModelResolution, { status: "ok" }>): AgentToolResult<any> {
    switch (resolution.status) {
        case "invalid_config":
            return {
                content: [{ type: "text", text: `Failed: Invalid web search model config at ${resolution.path}: ${resolution.error}. Fix the file or remove it to use the current conversation model.` }],
                details: {
                    error: "invalid_config",
                    configPath: resolution.path,
                    configError: resolution.error,
                    supportedProviders: SUPPORTED_PROVIDERS,
                }
            };
        case "configured_model_not_found":
            return {
                content: [{ type: "text", text: `Failed: Configured web search model ${resolution.provider}/${resolution.modelId} from ${resolution.path} is not a registered model. Fix the file or remove it to use the current conversation model.` }],
                details: {
                    error: "configured_model_not_found",
                    configPath: resolution.path,
                    configuredProvider: resolution.provider,
                    configuredModel: resolution.modelId,
                    supportedProviders: SUPPORTED_PROVIDERS,
                }
            };
        case "configured_model_unsupported":
            return unsupportedModelError(ctx, resolution.model, { configPath: resolution.path });
        case "current_model_unsupported":
            return missingConfigResult(ctx);
    }
}

function unsupportedModelError(_ctx: ExtensionContext, model: Model<Api>, opts: { configPath?: string }): AgentToolResult<any> {
    const reason = `${describeModel(model)} has no native web search (API: ${model.api})`;

    if (opts.configPath) {
        return {
            content: [{ type: "text", text: `Failed: Configured web search model ${reason}. Fix or remove ${opts.configPath} to use the current model.` }],
            details: {
                error: "unsupported_model",
                configPath: opts.configPath,
                configuredModel: describeModel(model),
                configuredProvider: model.provider,
                api: model.api,
            }
        };
    }

    return {
        content: [{ type: "text", text: `Failed: ${reason}. Select a search-capable model (Gemini, xAI Grok, OpenAI/Azure/Codex Responses, Anthropic, DeepSeek, Ollama Cloud) or set a dedicated search model in ${getWebSearchConfigPath()}.` }],
        details: {
            error: "unsupported_model",
            currentModel: describeModel(model),
            api: model.api,
            configPath: getWebSearchConfigPath(),
        }
    };
}

export function missingConfigResult(ctx: ExtensionContext): AgentToolResult<any> {
    if (ctx.model) return unsupportedModelError(ctx, ctx.model, {});
    return {
        content: [{ type: "text", text: "Failed: No model selected for web search." }],
        details: { error: "missing_config" }
    };
}

// Builds the failure result for a failed resolveWebSearchModel call by
// re-resolving. Kept for callers that resolved via getWebSearchModel.
export function missingWebSearchConfigResult(ctx: ExtensionContext): AgentToolResult<any> {
    const config = readWebSearchModelConfig();

    if (config.status === "invalid") {
        return webSearchModelError(ctx, { status: "invalid_config", path: config.path, error: config.error });
    }

    if (config.status === "configured") {
        const model = ctx.modelRegistry.find(config.provider, config.modelId);
        if (!model) {
            return webSearchModelError(ctx, { status: "configured_model_not_found", path: config.path, provider: config.provider, modelId: config.modelId });
        }
        return unsupportedModelError(ctx, model, { configPath: config.path });
    }

    return missingConfigResult(ctx);
}

export function errorResult(e: Error): AgentToolResult<any> {
    return { content: [{ type: "text", text: `Error: ${e.message}` }], details: { error: true } };
}
