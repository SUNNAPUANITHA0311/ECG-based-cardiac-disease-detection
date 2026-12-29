def generate_answer(question, results):
    if not results:
        return (
            "Sorry, I couldn't find relevant information "
            "in the available medical documents."
        )

    answer = "Here is the information I found:\n\n"

    for result in results:
        answer += result["text"] + "\n\n"

    answer += (
        "Important: This information is for educational purposes "
        "only. It is not a medical diagnosis. Please consult a "
        "qualified healthcare professional for medical advice."
    )

    return answer