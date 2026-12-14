"""Everything the language model reads or writes, in one place and in English.

    user (any language) -> guide.py: what the model is told            -> JSON plan in English
    JSON plan           -> plan.py: names, columns and goals resolved  -> engine requests (stats/, modelos/)
    engine results      -> digest.py: labelled figures in English      -> the model writes the answer
    answer              -> language.py: chat language and number format

The engines and the interface keep their own identifiers and texts; nothing outside this package depends on the words
the model uses. To support another chat language add a `Language` in language.py; the prompts do not change.
"""
