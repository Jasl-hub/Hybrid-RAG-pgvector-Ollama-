# """
# Query Expansion Service
# =======================
# Uses the local model to generate semantically diverse
# alternative phrasings of a user query, broadening hybrid-search recall.
# """

# import yaml
# import asyncio
# from pathlib import Path
# from typing import List
# from spellchecker import SpellChecker
# from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
# import torch
# from concurrent.futures import ThreadPoolExecutor

# PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "config" / "prompts"

# # ─── Path to your local model ────────────────────────────────────────────────
# LOCAL_MODEL_PATH = r"C:\Users\master\Downloads\RAG_\models\llama3.2-3b-instruct"
# # ─────────────────────────────────────────────────────────────────────────────


# class StopOnPhrases(StoppingCriteria):
#     """Stops generation as soon as any full stop phrase appears at end of output."""
#     def __init__(self, stop_token_ids_list: List[List[int]]):
#         self.stop_token_ids_list = stop_token_ids_list

#     def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
#         for stop_ids in self.stop_token_ids_list:
#             if input_ids[0][-len(stop_ids):].tolist() == stop_ids:
#                 return True
#         return False


# class QueryExpansionService:
#     """
#     Generates N alternative phrasings of a user query via local LLM.
#     Always returns at least [original_query] so the pipeline degrades gracefully.
#     """

#     def __init__(self):
#         self.model_path = LOCAL_MODEL_PATH
#         self._prompt_template: str | None = None
#         self._executor = ThreadPoolExecutor(max_workers=1)

#         # Spell checker for query correction
#         self.spell = SpellChecker()
#         print("[QueryExpansion] SpellChecker loaded.")

#         print(f"[QueryExpansion] Loading model from: {self.model_path}")
#         self.tokenizer = AutoTokenizer.from_pretrained(
#             self.model_path,
#             trust_remote_code=True,
#         )
#         self.model = AutoModelForCausalLM.from_pretrained(
#             self.model_path,
#             torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#             device_map="auto",
#             trust_remote_code=True,
#         )
#         self.model.eval()
#         self.device = next(self.model.parameters()).device

#         # Pre-build stopping criteria
#         stop_phrases = ["### User:", "### System:", "# Instruction", "\nQuestion:", "\nQ:"]
#         stop_token_ids_list = [
#             self.tokenizer.encode(p, add_special_tokens=False)
#             for p in stop_phrases
#         ]
#         self._stopping_criteria = StoppingCriteriaList([
#             StopOnPhrases(stop_token_ids_list)
#         ])

#         print(f"[QueryExpansion] Model loaded on: {self.device}")

#     def _load_prompt_template(self) -> str:
#         if self._prompt_template is not None:
#             return self._prompt_template

#         prompt_path = PROMPTS_DIR / "query_expansion_prompt.yml"
#         if prompt_path.exists():
#             with open(prompt_path, "r", encoding="utf-8") as f:
#                 data = yaml.safe_load(f)
#                 self._prompt_template = data.get("system_prompt", "")
#         else:
#             self._prompt_template = (
#                 "Generate exactly {{n}} alternative phrasings of the following query. "
#                 "Output ONLY the rephrased queries, one per line, no numbering.\n\nQuery: {{query}}"
#             )
#         return self._prompt_template

#     def _build_prompt(self, system: str) -> str:
#         # Remove chat-style wrapper — base model works better with direct continuation
#         return system  # The YAML prompt already ends with "Rewritten:" as the continuation cue
    

#     def _parse_expanded(self, raw: str, original_query: str, n: int) -> list[str]:
#         """Defensively parse LLM output, filtering out any reasoning/commentary."""
#         JUNK_PHRASES = [
#             "rule", "matches", "doesn't", "question", "subtopic",
#             "interpretation", "template", "prompt", "qualitative",
#             "quantitative", "passes", "fall under", "instruction",
#             "rewritten", "query:", "example", "note:", "output"
#         ]
        
#         cleaned = []
#         for line in raw.strip().splitlines():
#             line = line.strip()
#             if not line:
#                 continue
#             # Skip lines with junk/meta-commentary
#             if any(phrase in line.lower() for phrase in JUNK_PHRASES):
#                 continue
#             # Skip lines that are too long (model rambling)
#             if len(line) > 200:
#                 continue
#             # Strip leading numbering or bullets if present
#             if line and line[0] in "#-*":
#                 line = line.lstrip("#-*[ ]0123456789.)").strip()
#             # Skip duplicates and original
#             if line and line.lower() != original_query.lower() and line not in cleaned:
#                 cleaned.append(line)

#         if cleaned:
#             return [original_query] + cleaned[:n]
        
#         print(f"[QueryExpansion] Bad output, falling back to original query only.")
#         return [original_query]

#     def _correct_spelling(self, query: str) -> str:
#         """Correct spelling errors in the query using pyspellchecker."""
#         words = query.split()
#         corrected = []
#         for word in words:
#             correction = self.spell.correction(word)
#             corrected.append(correction if correction else word)
#         result = " ".join(corrected)
#         if result != query:
#             print(f"[SpellCorrection] '{query}' → '{result}'")
#         return result

#     async def expand_query(self, query: str, n: int = 3) -> list[str]:
#         try:
#             query = self._correct_spelling(query)

#             words = query.strip().split()
#             if len(words) <= 2:
#                 print(f"[INFO] Query too short, skipping expansion: '{query}'")
#                 return [query]

#             system_prompt = (
#                 self._load_prompt_template()
#                 .replace("{{n}}", str(n))
#                 .replace("{{query}}", query)
#             )
#             prompt = self._build_prompt(system_prompt)

#             loop = asyncio.get_event_loop()
#             raw = await loop.run_in_executor(self._executor, self._run_inference, prompt)

#             result = self._parse_expanded(raw, query, n)
#             print(f"[QueryExpansion] {len(result)} queries for '{query}':")
#             for i, q in enumerate(result):
#                 print(f"  [{i}] {q}")
#             return result

#         except Exception as e:
#             print(f"[WARN] Query expansion failed: {e}. Falling back to original.")
#             return [query]

#     def _run_inference(self, prompt: str) -> str:
#         inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
#         input_len = inputs["input_ids"].shape[-1]

#         with torch.no_grad():
#             output_ids = self.model.generate(
#                 **inputs,
#                 max_new_tokens=128,
#                 temperature=0.7,
#                 do_sample=True,
#                 pad_token_id=self.tokenizer.eos_token_id,
#                 eos_token_id=self.tokenizer.eos_token_id,
#                 repetition_penalty=1.3,
#                 no_repeat_ngram_size=5,
#                 stopping_criteria=self._stopping_criteria,
#             )

#         generated = output_ids[0][input_len:]
#         text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

#         # Hard trim at any stop phrase
#         for stop_str in ["### User:", "### System:", "# Instruction", "\nQuestion:", "\nQ:"]:
#             if stop_str in text:
#                 text = text.split(stop_str)[0].strip()

#         return text

#     # The first definition of expand_query is used, retaining _parse_expanded defense mechanisms.

# query_expansion_service = QueryExpansionService()

# if __name__ == "__main__":
#     response = asyncio.run(
#         query_expansion_service.expand_query("What is specific heat capacity?")
#     )
#     print(response)