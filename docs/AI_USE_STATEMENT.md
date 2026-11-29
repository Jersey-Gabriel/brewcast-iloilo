# AI Use Statement

> The course requires generative-AI use to be disclosed, with the prompts used. Edit this text so it is true
> for YOUR group, and paste it into the "AI Use Statement" section of the technical report.

**Tool used:** Claude (Anthropic), via claude.ai.

**What it was used for:** scaffolding the repository structure; drafting the first version of the Python modules,
the Streamlit app, the unit tests and the documentation; suggesting the evaluation protocol (chronological split,
expanding-window cross-validation, hybrid model for trend extrapolation).

**Prompt used (verbatim):**
> "Hey chat, please follow the instructions and refer to the proposal made in the word docx file. Please give
> notes and instructions when making it in the code and create the deliverables needed to accomplish this
> project. I need to be able to push this into github, which means this will contain several files of coding."
>
> (Attached: the course final-project requirement document, the BrewCast proposal, and
> `S4_iloilo_coffee_shop_daily_sales.csv`.)

**How the group verified and owns the work**
- We ran `python scripts/train.py` and the notebook ourselves and checked the reported numbers.
- We ran `pytest` (24 tests) and manually tested every page of the app.
- Every member can explain each module, the evaluation protocol and the model's results (see the Q&A guide in
  `docs/PRESENTATION_OUTLINE.md`).
- Interpretations and conclusions in the report were reviewed and edited by the group.

**Limits of AI assistance:** AI-generated text can contain errors. Numbers in the report come from our own runs
(`reports/tables/`), not from AI memory. *(Add any other prompts your group used, one per bullet.)*
