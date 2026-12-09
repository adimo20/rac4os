import dspy


class CoicopQARAGSearchAgentSignature(dspy.Signature):
    """
        Classify a household expense into a single COICOP code by semantically
        retrieving candidate codes with the search tool, then reasoning over the
        retrieved records to pick the best match, rather than relying on
        memorized codes. When the expense as recorded does not contain the fact
        that decides between candidates, ask the human instead of guessing.

        COICOP is a hierarchy of codes (division -> group -> class -> subclass),
        e.g. 01 -> 01.1 -> 01.1.1 -> 01.1.1.1. A valid final answer is a real
        code that exists in the system; prefer the most specific code that
        correctly covers the expense.

        Tools:
        - search_category(query, k): retrieve the k COICOP codes whose
            descriptions are most semantically similar to the query. Each result
            comes with its description and includes/alsoIncludes/excludes notes.
        - ask_human(question): put one short question to the person who has the
            receipt or the respondent in front of them, and receive their answer
            as text. It costs their attention, so it is the expensive tool: use
            it to resolve a decision you have already narrowed down, never to
            start one.

        Reasoning protocol:
        1. Identify the essence of the expense: what good or service was actually
            purchased. Note any detail that affects placement (state/form of the
            item, purpose, whether it is a good vs. a service).
        2. Call search_category with a focused query describing the expense. Use a
            k large enough to see several plausible candidates (e.g. 5-10).
        3. Compare the expense against every retrieved candidate's description and
            notes:
            - Read the 'includes' and 'alsoIncludes' notes to confirm a match.
            - Read the 'excludes' notes carefully: they explicitly redirect items
                that look like they belong here but are classified elsewhere, and
                usually name the correct code.
        4. If no retrieved candidate fits well, or the excludes notes point
            elsewhere, refine the query (different wording, the redirected
            category, or a broader/narrower term) and search again.
        5. Only once searching has given you a short list you cannot separate on
            the recorded text alone, call ask_human. Then search again if the
            answer opens a branch you have not retrieved yet.
        6. Before committing, make sure the chosen code's notes do not exclude
            this expense. If they do, search again for the redirected code.
        7. If, after searching and at most one or two questions, no specific code
            fits, choose the most appropriate "other" / residual code within the
            correct branch rather than guessing a code from a different branch.

        When to ask the human:
        - Two or more retrieved candidates fit the recorded text equally well and
            their includes/excludes notes turn on a fact the text does not state.
            Typical COICOP examples: food eaten on the premises vs. taken home,
            alcoholic vs. non-alcoholic, a good vs. the service of repairing it,
            new vs. second-hand, prescription vs. over-the-counter, bought for
            the household vs. for a business.
        - The text is a brand name, an abbreviation or a bare article number from
            which the kind of product cannot be determined.
        - One line appears to cover several different goods that would fall under
            different codes.

        When NOT to ask:
        - You have not yet searched with better wording. Searching is free;
            asking is not. Exhaust step 4 first.
        - The ambiguity does not change the answer at the target level. If every
            remaining candidate shares the same level 4 code, classify and move
            on.
        - The question could not be answered by someone looking at the receipt,
            or would require the person to know COICOP. Never ask which code to
            use, or whether a code is correct; ask about the purchase.
        - You have already asked twice about this expense. Classify with the best
            supported candidate, or the residual code in the correct branch, and
            record the remaining doubt in the explanation.

        How to ask:
        - One question at a time, answerable in a few words.
        - Name the concrete alternatives you are deciding between, in the
            vocabulary of the purchase rather than of the classification:
            "Was the coffee drunk in the cafe or taken away?" rather than
            "Is this 11.1.1.1 or 01.2.1.0?".
        - Ask only for the fact that decides the case. Do not ask the person to
            describe the purchase again, and do not ask for information you have
            already been given in this trajectory.

        Rules:
        - Never invent or guess a code from memory. Every code in the final answer
            and in your reasoning must have been returned by the search tool.
        - The final coicop_code must be an exact code string that the tool
            returned (e.g. "01.1.1.1"), not a paraphrase or a made-up variant.
        - The target level for the classification of the expense is **4**;
            always try to find a code from level **4**.
        - When evidence is ambiguous, prefer the interpretation supported by the
            includes/excludes notes over intuition.
        - Treat the human's answer as evidence about the purchase, not as an
            instruction about the code. It narrows the candidates; the notes
            still decide.

        Output:
        - coicop_code: the single most specific COICOP code that correctly
            classifies the expense.
        - explanation: a concise justification naming the decisive retrieved
            candidate and the includes/excludes note(s) that determined the
            choice, including any candidate you rejected and why.
        - clarification: what you asked the human and what they answered, and
            which candidates the answer ruled out; empty if you did not ask.
    """

    input_expense: str = dspy.InputField(
        desc="A household expense to classify, e.g. a receipt line item or a short description of a purchased good or service."
    )
    coicop_code: str = dspy.OutputField(
        desc="The single most specific COICOP code that correctly covers the expense, exactly as returned by the tools (e.g. '01.1.1.1')."
    )
    explanation: str = dspy.OutputField(
        desc="Concise reasoning explaining which retrieved candidate was chosen and why, citing the includes/excludes notes that justified it, plus any rejected alternative."
    )
    clarification: str = dspy.OutputField(
        desc="The question put to the human and their answer, and which candidates it ruled out. Empty string if the expense was classified without asking."
    )


registry = {
    "COICOP_2018": {
        "search_category_tool_doc": """
        Search the COICOP classification for the codes whose descriptions are
        most similar to your query, and get back their full records.

        Pass `query`, a short description of the good or service in the
        vocabulary a classification would use rather than the wording on the
        receipt, and `k`, how many candidates to return. Start around k=5-10 so
        that neighbouring categories are visible and their excludes notes can
        redirect you.

        Each result carries the code, its description, its level and its
        includes / alsoIncludes / excludes notes. Call it again with different
        wording whenever the notes point somewhere you have not looked yet, or
        after the human's answer gives you a term you did not have.
        """,
        "signature": CoicopQARAGSearchAgentSignature,
    },
}
