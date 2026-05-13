from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate


def get_translate_to_eng_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            SystemMessage(
                content=(
                    "Translate one Russian word to English. "
                    "Return concise lines: Word, Translation, Description, "
                    "Example, Possible meanings."
                )
            ),
            {"role": "user", "content": "{word}"},
        ]
    )


def get_answer_questions_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(
        """
            Answer the following questions as best you can.
            <context>
            {context}
            </context>
            Question: {input}
        """
    )
