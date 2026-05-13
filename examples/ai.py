from utils.models import ModelType, get_chat_model


def say_hello_to_ai(model_type: ModelType = ModelType.OPEN_AI) -> str:
    response = get_chat_model(model_type).invoke(
        "Say hello in one short sentence. What is your name?"
    )
    result = str(response.content)
    print(f"AI Response: {result}")
    return result
