def load_dataset(path):
    dataset = []
    with open(path, 'r', encoding="utf-8") as file:
        dataset = file.readlines()
        print(f'Loaded {len(dataset)} entries')
    return dataset

def cosine_similarity(a, b):
    dot_product = sum([x * y for x, y in zip(a, b)])
    norm_a = sum([x ** 2 for x in a]) ** 0.5
    norm_b = sum([x ** 2 for x in b]) ** 0.5
    return dot_product / (norm_a * norm_b)