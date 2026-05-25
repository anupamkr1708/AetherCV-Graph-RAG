def average_word_count(texts):

    if not texts:
        return 0

    total = 0

    for text in texts:
        total += len(text.split())

    return total / len(texts)


def response_lengths(texts):

    return [
        len(text.split())
        for text in texts
    ]


def empty_response_ratio(texts):

    if not texts:
        return 0

    empty = 0

    for text in texts:

        if not text.strip():
            empty += 1

    return empty / len(texts)