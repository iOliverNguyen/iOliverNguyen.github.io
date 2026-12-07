// anatomy.js: turn a parsed header (MI.st / MI.gguf) into a model's anatomy.
// Groups tensors into embeddings, layers and the head; gives each a role; derives layers, width, vocab, params, bytes.
// Explicit metadata wins over guessing. Anything unmatched is listed as "other", never dropped.
(function (MI) {
  const LAYER = /(?:^|\.)(?:h|layers|blk|layer|block|blocks)\.(\d+)\./;

  // [role, test] in priority order. Roles: embed, pos, attn, mlp, router, norm, head, buffer, other.
  const RULES = [
    ['buffer', /(?:^|\.)attn\.(?:masked_)?bias$|rotary_emb\.inv_freq$|^rope_freqs\.weight$/],
    ['pos', /(?:^|\.)wpe\.weight$|position_embd|position_embeddings/],
    ['embed', /(?:^|\.)wte\.weight$|embed_tokens|token_embd|word_embeddings|tok_embeddings/],
    ['head', /^lm_head\.|^output\.weight$|^output\.bias$/],
    ['router', /ffn_gate_inp|mlp\.gate\.weight$|block_sparse_moe\.gate\.weight$|router/],
    ['norm', /(?:^|\.)ln_\w*\.|layernorm|layer_norm|_norm\.|\.norm\.|^norm\.|^model\.norm\.|output_norm/],
    ['attn', /attn|attention/],
    ['mlp', /mlp|ffn|feed_forward|experts/],
  ];
  const EXPERTS = /experts\.\d+\.|_exps\./;

  function roleOf(name) {
    for (const [role, re] of RULES) if (re.test(name)) return role;
    return 'other';
  }

  // metadata lookups: GGUF keys are "<arch>.<key>"; safetensors may carry a config (frog-namer) or a dropped config.json
  function meta(parsed, config) {
    const m = parsed.metadata || {}, out = {};
    if (parsed.format === 'gguf') {
      const a = m['general.architecture'];
      out.arch = a; out.name = m['general.name'];
      out.heads = m[a + '.attention.head_count']; out.kvHeads = m[a + '.attention.head_count_kv'];
      out.ctx = m[a + '.context_length']; out.layers = m[a + '.block_count']; out.width = m[a + '.embedding_length'];
      out.experts = m[a + '.expert_count']; out.expertsUsed = m[a + '.expert_used_count'];
      out.fileType = m['general.file_type'];
      const tok = m['tokenizer.ggml.tokens'];
      out.tokenizer = tok ? { model: m['tokenizer.ggml.model'], count: tok.array ? tok.count : tok.length } : null;
    } else {
      let c = config || null;
      if (!c && typeof m.config === 'string') { try { const j = JSON.parse(m.config); c = { num_attention_heads: j.H, n_ctx: j.T, n_layer: j.L, n_embd: j.d }; } catch (e) { /* not ours */ } }
      if (c) {
        out.heads = c.num_attention_heads || c.n_head; out.kvHeads = c.num_key_value_heads;
        out.ctx = c.max_position_embeddings || c.n_ctx || c.n_positions; out.layers = c.num_hidden_layers || c.n_layer;
        out.width = c.hidden_size || c.n_embd; out.experts = c.num_local_experts || c.num_experts; out.expertsUsed = c.num_experts_per_tok;
        out.arch = (c.architectures && c.architectures[0]) || c.model_type;
      }
    }
    return out;
  }

  function family(tensors, md) {
    if (md.arch) return md.arch;
    const has = (re) => tensors.some((t) => re.test(t.name));
    if (has(/attn\.c_attn/)) return 'GPT-2 style';
    if (has(/q_proj/) && has(/gate_proj/)) return has(EXPERTS) ? 'Llama style, mixture of experts' : 'Llama style';
    return 'unknown';
  }

  // parsed: {format, tensors:[{name,dtype,shape,elements,bytes}], metadata, fileSize}; config: optional config.json object
  function analyze(parsed, config) {
    const md = meta(parsed, config);
    const tensors = parsed.tensors.map((t) => {
      const m = t.name.match(LAYER);
      const role = roleOf(t.name);
      return Object.assign({}, t, { role, layer: m ? +m[1] : null, expert: EXPERTS.test(t.name), buffer: role === 'buffer' });
    });
    let params = 0, bufferBytes = 0, bytes = 0, expertParams = 0, unknownBytes = 0;
    const dtypes = {};
    for (const t of tensors) {
      if (t.bytes == null) unknownBytes++; else bytes += t.bytes;
      if (t.buffer) { bufferBytes += t.bytes || 0; continue; }
      params += t.elements;
      if (t.expert) expertParams += t.elements;
      dtypes[t.dtype] = (dtypes[t.dtype] || 0) + (t.bytes || 0);
    }
    const layerIds = tensors.filter((t) => t.layer != null).map((t) => t.layer);
    const L = layerIds.length ? Math.max(...layerIds) + 1 : 0;
    const emb = tensors.find((t) => t.role === 'embed' && t.shape.length === 2);
    const pos = tensors.find((t) => t.role === 'pos' && t.shape.length === 2);
    const head = tensors.find((t) => t.role === 'head' && t.shape.length === 2);
    const V = emb ? emb.shape[0] : head ? Math.max(...head.shape) : null;
    const d = md.width || (emb ? emb.shape[1] : null);

    // per-layer parameter tallies by role (for the layer strip)
    const layers = [];
    for (let i = 0; i < L; i++) layers.push({ index: i, params: 0, bytes: 0, roles: {}, tensors: [] });
    const outside = { before: [], after: [] };
    for (const t of tensors) {
      if (t.layer != null) {
        const g = layers[t.layer];
        g.tensors.push(t);
        if (!t.buffer) { g.params += t.elements; g.roles[t.role] = (g.roles[t.role] || 0) + t.elements; }
        g.bytes += t.bytes || 0;
      } else (t.role === 'embed' || t.role === 'pos' ? outside.before : outside.after).push(t);
    }

    let activeParams = null;
    const nExp = md.experts || null, used = md.expertsUsed || null;
    if (expertParams && nExp && used) activeParams = params - expertParams + expertParams * used / nExp;

    return {
      format: parsed.format, family: family(tensors, md), meta: md,
      layers: L, width: d, vocab: V, heads: md.heads || null, kvHeads: md.kvHeads || null,
      ctx: md.ctx || (pos ? pos.shape[0] : null),
      tied: !head && !!emb,
      params, bytes, bufferBytes, unknownBytes, fileSize: parsed.fileSize, dtypes,
      experts: expertParams ? { count: nExp, used, params: expertParams } : null, activeParams,
      tensors, layerGroups: layers, outside,
      other: tensors.filter((t) => t.role === 'other').map((t) => t.name),
      warnings: (parsed.warnings || []).slice(),
    };
  }

  MI.anatomy = { analyze, roleOf };
})(globalThis.MI = globalThis.MI || {});
