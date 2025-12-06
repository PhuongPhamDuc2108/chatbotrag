# patch_vintern_cache.py
from pathlib import Path

def patch_file(p: Path):
    text = p.read_text(encoding='utf-8')
    start_marker = "self.vision_config = InternVisionConfig(**vision_config)"
    end_marker = "\n        self.use_backbone_lora = use_backbone_lora"
    i = text.find(start_marker)
    j = text.find(end_marker, i)
    if i == -1 or j == -1:
        print(f"[SKIP] Markers not found in {p}")
        return False

    new_block = start_marker + """

        # Safely read architectures from llm_config (may be missing in some HF revisions)
        arch_list = llm_config.get('architectures') if isinstance(llm_config, dict) else None
        arch_name = arch_list[0] if isinstance(arch_list, (list, tuple)) and len(arch_list) > 0 else None

        if arch_name == 'LlamaForCausalLM':
            self.llm_config = LlamaConfig(**llm_config)
        elif arch_name == 'Qwen2ForCausalLM':
            self.llm_config = Qwen2Config(**llm_config)
        else:
            logger.warning("⚠️ llm_config missing or unsupported; falling back to LlamaConfig. llm_config keys: %s", list(llm_config.keys()) if isinstance(llm_config, dict) else type(llm_config))
            try:
                self.llm_config = LlamaConfig(**llm_config)
            except Exception as e:
                logger.error("Failed to init LlamaConfig from llm_config: %s. Creating default LlamaConfig()", e)
                self.llm_config = LlamaConfig()
"""

    new_text = text[:i] + new_block + text[j:]
    p.write_text(new_text, encoding='utf-8')
    print(f"[PATCHED] {p}")
    return True

def main():
    home = Path.home()
    candidates = list(home.glob(".cache/huggingface/modules/transformers_modules/**/configuration_internvl_chat.py"))
    if not candidates:
        print("No matching files found under cache. Nếu bạn dùng đường dẫn khác, chỉnh lại glob.")
        return
    for p in candidates:
        try:
            patch_file(p)
        except Exception as e:
            print("Error patching", p, e)

if __name__ == '__main__':
    main()
