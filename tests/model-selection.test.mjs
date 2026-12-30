import test from 'node:test';
import assert from 'node:assert/strict';
import { getModel, getWebSearchModel, resolveWebSearchModel, missingConfigResult, missingWebSearchConfigResult } from '../src/utils.ts';
import { createMockCtx as mockCtx, withAgentDir, withWebSearchConfig } from './helpers.mjs';

test('getModel does not fall back to another configured supported model', async () => {
  const currentModel = {
    id: 'local-test',
    provider: 'local-provider',
    api: 'openai-chat-completions',
    baseUrl: 'https://example.test/local',
    headers: {},
  };
  const supportedModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = {
    model: currentModel,
    modelRegistry: {
      getAvailable() {
        return [currentModel, supportedModel];
      },
    },
  };

  assert.equal(await getModel(ctx), undefined);
  const result = missingConfigResult(ctx);
  assert.match(result.content[0].text, /no native web search/);
  assert.match(result.content[0].text, /openai-chat-completions/);
  assert.match(result.content[0].text, /web-search\.json/);
  assert.equal(result.details.error, 'unsupported_model');
  assert.equal(result.details.api, 'openai-chat-completions');
  assert.equal(result.details.currentModel, 'local-test (local-provider/openai-chat-completions)');
});

test('getModel accepts Azure OpenAI Responses models', async () => {
  const model = {
    id: 'gpt-5.6-terra',
    provider: 'azure-openai',
    api: 'azure-openai-responses',
    baseUrl: 'https://example-resource.cognitiveservices.azure.com/openai/v1',
    headers: {},
  };
  const ctx = {
    model,
    modelRegistry: {
      getAvailable() {
        return [model];
      },
    },
  };

  assert.equal(await getModel(ctx), model);
});

test('getModel accepts openai-codex Responses models', async () => {
  const model = {
    id: 'gpt-5.5',
    provider: 'openai-codex',
    api: 'openai-codex-responses',
    baseUrl: 'https://chatgpt.com/backend-api',
    headers: {},
  };
  const ctx = {
    model,
    modelRegistry: {
      getAvailable() {
        return [model];
      },
    },
  };

  assert.equal(await getModel(ctx), model);
});

test('getModel accepts xAI Responses models and rejects xAI Completions models', async () => {
  const model = {
    id: 'grok-4.6',
    provider: 'xai',
    api: 'openai-responses',
    baseUrl: 'https://api.x.ai/v1',
    headers: {},
  };
  const ctx = {
    model,
    modelRegistry: {
      getAvailable() {
        return [model];
      },
    },
  };

  assert.equal(await getModel(ctx), model);
  assert.equal(await getModel({
    ...ctx,
    model: { ...model, api: 'openai-completions' },
  }), undefined);
});

test('getWebSearchModel prefers explicit config over current conversation model', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test' }, async () => {
    assert.equal(await getWebSearchModel(ctx), configuredModel);
  });
});

test('getWebSearchModel respects PI_CODING_AGENT_DIR for the default config path', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withAgentDir({ 'web-search.json': { provider: 'proxy-provider', model: 'gpt-test' } }, async () => {
    assert.equal(await getWebSearchModel(ctx), configuredModel);
  });
});

test('getWebSearchModel reports unsupported configured model instead of falling back', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const unsupportedConfiguredModel = {
    id: 'local-test',
    provider: 'local-provider',
    api: 'openai-chat-completions',
    baseUrl: 'https://example.test/local',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, unsupportedConfiguredModel] });

  await withWebSearchConfig({ provider: 'local-provider', model: 'local-test' }, async (configPath) => {
    assert.equal(await getWebSearchModel(ctx), undefined);
    const result = missingWebSearchConfigResult(ctx);
    assert.match(result.content[0].text, /Configured web search model local-test/i);
    assert.match(result.content[0].text, /no native web search/i);
    assert.match(result.content[0].text, /openai-chat-completions/);
    assert.equal(result.details.error, 'unsupported_model');
    assert.equal(result.details.configPath, configPath);
    assert.equal(result.details.api, 'openai-chat-completions');
  });
});

test('getWebSearchModel with preferCurrentModel keeps a supported conversation model', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test', preferCurrentModel: true }, async () => {
    assert.equal(await getWebSearchModel(ctx), currentModel);
  });
});

test('getWebSearchModel with preferCurrentModel uses the configured model for chat-only models', async () => {
  const currentModel = {
    id: 'local-test',
    provider: 'local-provider',
    api: 'openai-chat-completions',
    baseUrl: 'https://example.test/local',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test', preferCurrentModel: true }, async () => {
    assert.equal(await getWebSearchModel(ctx), configuredModel);
  });
});

test('getWebSearchModel keeps pinning every search when preferCurrentModel is false or omitted', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test', preferCurrentModel: false }, async () => {
    assert.equal(await getWebSearchModel(ctx), configuredModel);
  });
  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test' }, async () => {
    assert.equal(await getWebSearchModel(ctx), configuredModel);
  });
});

test('getWebSearchModel rejects a non-boolean preferCurrentModel', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test', preferCurrentModel: 'yes' }, async (configPath) => {
    assert.equal(await getWebSearchModel(ctx), undefined);
    const result = missingWebSearchConfigResult(ctx);
    assert.match(result.content[0].text, /Invalid preferCurrentModel/);
    assert.equal(result.details.error, 'invalid_config');
    assert.equal(result.details.configPath, configPath);
  });
});

test('resolveWebSearchModel with preferCurrentModel keeps a supported conversation model', async () => {
  const currentModel = {
    id: 'current-test',
    provider: 'current-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/current',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test', preferCurrentModel: true }, async () => {
    const resolved = await resolveWebSearchModel(ctx);
    assert.equal(resolved.status, 'ok');
    assert.equal(resolved.model, currentModel);
  });
});

test('resolveWebSearchModel with preferCurrentModel uses the configured model for chat-only models', async () => {
  const currentModel = {
    id: 'local-test',
    provider: 'local-provider',
    api: 'openai-chat-completions',
    baseUrl: 'https://example.test/local',
    headers: {},
  };
  const configuredModel = {
    id: 'gpt-test',
    provider: 'proxy-provider',
    api: 'openai-responses',
    baseUrl: 'https://example.test/v1',
    headers: {},
  };
  const ctx = mockCtx('test-key', currentModel, undefined, undefined, { models: [currentModel, configuredModel] });

  await withWebSearchConfig({ provider: 'proxy-provider', model: 'gpt-test', preferCurrentModel: true, thinking: 'low' }, async () => {
    const resolved = await resolveWebSearchModel(ctx);
    assert.equal(resolved.status, 'ok');
    assert.equal(resolved.model, configuredModel);
    assert.equal(resolved.thinkingLevel, 'low');
  });
});

const opus = { id: 'claude-opus-test', provider: 'anthropic', api: 'anthropic-messages', baseUrl: 'https://example.test/anthropic', headers: {} };
const sonnet = { id: 'claude-sonnet-test', provider: 'anthropic', api: 'anthropic-messages', baseUrl: 'https://example.test/anthropic', headers: {} };
const codex = { id: 'gpt-big', provider: 'openai-codex', api: 'openai-codex-responses', baseUrl: 'https://example.test/codex', headers: {} };
const codexMini = { id: 'gpt-mini', provider: 'openai-codex', api: 'openai-codex-responses', baseUrl: 'https://example.test/codex', headers: {} };
const all = [opus, sonnet, codex, codexMini];

test('searchModels picks the lighter model for the conversation provider', async () => {
  const { getUrlContextModel } = await import('../src/utils.ts');
  await withWebSearchConfig({ searchModels: { anthropic: 'claude-sonnet-test', 'openai-codex': { model: 'gpt-mini', thinking: 'low' } } }, async () => {
    const onClaude = await resolveWebSearchModel(mockCtx('k', opus, undefined, undefined, { models: all }));
    assert.equal(onClaude.status, 'ok');
    assert.equal(onClaude.model.id, 'claude-sonnet-test');

    const onCodex = await resolveWebSearchModel(mockCtx('k', codex, undefined, undefined, { models: all }));
    assert.equal(onCodex.model.id, 'gpt-mini');
    assert.equal(onCodex.thinkingLevel, 'low');

    // url_context follows the same per-provider choice.
    assert.equal((await getUrlContextModel(mockCtx('k', opus, undefined, undefined, { models: all }))).id, 'claude-sonnet-test');
  });
});

test('searchModels falls back to the conversation model for providers without an entry', async () => {
  await withWebSearchConfig({ searchModels: { anthropic: 'claude-sonnet-test' } }, async () => {
    const onCodex = await resolveWebSearchModel(mockCtx('k', codex, undefined, undefined, { models: all }));
    assert.equal(onCodex.status, 'ok');
    assert.equal(onCodex.model.id, 'gpt-big');
  });
});

test('searchModels reports a missing model instead of silently using another one', async () => {
  await withWebSearchConfig({ searchModels: { anthropic: 'claude-does-not-exist' } }, async () => {
    const result = await resolveWebSearchModel(mockCtx('k', opus, undefined, undefined, { models: all }));
    assert.equal(result.status, 'configured_model_not_found');
    assert.equal(result.modelId, 'claude-does-not-exist');
  });
});

test('searchModels rejects malformed entries', async () => {
  await withWebSearchConfig({ searchModels: { anthropic: { thinking: 'low' } } }, async () => {
    const result = await resolveWebSearchModel(mockCtx('k', opus, undefined, undefined, { models: all }));
    assert.equal(result.status, 'invalid_config');
    assert.match(result.error, /searchModels\.anthropic/);
  });
});

test('searchModels entry for a provider covers its "<provider>-<name>" accounts', async () => {
  const work = { id: 'claude-opus-test', provider: 'anthropic-work', api: 'anthropic-messages', baseUrl: 'https://example.test/anthropic', headers: {} };
  const workSonnet = { ...work, id: 'claude-sonnet-test' };
  await withWebSearchConfig({ searchModels: { anthropic: 'claude-sonnet-test' } }, async () => {
    const r = await resolveWebSearchModel(mockCtx('k', work, undefined, undefined, { models: [work, workSonnet] }));
    assert.equal(r.status, 'ok');
    assert.equal(r.model.provider, 'anthropic-work');
    assert.equal(r.model.id, 'claude-sonnet-test');
  });
});
