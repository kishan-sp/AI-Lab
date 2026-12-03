1. **Input (`input_ids`, `attention_mask`)**: The formatted prompt converted into token ID numbers, plus a 1/0 mask showing which tokens are real text vs. padding.
   - *Simpler:* Models only read numbers, so the tokenizer turns words into locker-number IDs (`input_ids`) and uses `attention_mask` (`1` = real word, `0` = blank filler) so every example in a batch has the same length.

2. **Gemma 4 Backbone (`AutoModel`, no `lm_head`)**: Reads the entire conversation + KB metadata and builds a rich numerical representation of every token, with the text-generation layer removed so it can never output words.
   - *Simpler:* Think of it as the "reading brain" of Gemma without its mouth (`lm_head`)—it understands the Hinglish chat and KB metadata, then outputs pure meaning vectors instead of text.

3. **4-bit NF4 + LoRA**: Compresses Gemma's frozen weights to fit on a free Colab GPU, and attaches tiny trainable adapter layers onto its attention projections (`q, k, v, o`) so it learns your RAG task fast.
   - *Simpler:* Instead of retraining billions of heavy weights, we freeze the shrunk 4-bit model and only train tiny "sticky-note" adapters (`LoRA`) attached to how it pays attention to words.

4. **`_pool_last_token`**: Grabs only the final real token's vector (`[DECIDE]`), which summarizes the whole prompt into one fixed-size list of numbers.
   - *Simpler:* Since Gemma reads left-to-right, the very last real token (`[DECIDE]`) has already "seen" the whole chat and KB—so we just grab that one summary vector and ignore the rest.

5. **Dropout (0.1)**: Randomly zeroes 10% of those numbers during training so the model doesn't memorize the 150 examples.
   - *Simpler:* Like studying with 10% of your notes blacked out—it forces the model to learn general patterns instead of memorizing specific examples.

6. **`needs_rag_head` (`Linear(hidden, 2)`)**: Turns that summary vector into 2 raw scores (`[No RAG, Yes RAG]`).
   - *Simpler:* A tiny 2-button calculator that votes how strongly the summary vector leans toward "Skip RAG" vs. "Run RAG."

7. **`query_type_head` (`Linear(hidden, 4)`)**: Turns the same summary vector into 4 raw scores (one for each `QueryType` category).
   - *Simpler:* A 4-button calculator running in parallel that scores `greeting_chitchat`, `general_knowledge`, `private_docs_rag`, and `clarification_needed` all at once.

8. **`confidence_head` (`Linear(hidden, 1) + Sigmoid`)**: Turns the same summary vector into a single confidence number squeezed between `0.0` and `1.0`.
   - *Simpler:* A single meter that outputs how sure the model is overall, with `Sigmoid` squashing any raw number cleanly into `0%–100%`.

9. **Temperature Buffers (`temp_needs_rag`, `temp_query_type`)**: Two calibration dials (set to `1.0` during training, tuned in Step 4) that divide the raw scores to stop the model from being overconfident.
   - *Simpler:* Volume knobs adjusted after training—if the model screams `99%` when it's only right `80%` of the time, dividing by `T > 1` cools its scores down to match reality.

10. **`compute_calibration_loss` (KL-Div + Brier + MSE)**: Grades all 3 heads at once by comparing their predicted percentages against the Teacher's soft percentages, punishing overconfident wrong guesses.
    - *Simpler:* The report card during training—`KL-Div` checks if the student's percentages match the Teacher's uncertainty, `Brier` fines it heavily for being confidently wrong, and `MSE` keeps `confidence_score` accurate.
