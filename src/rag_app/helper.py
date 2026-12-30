def load_dataset(path):
    dataset = []
    with open(path, 'r', encoding="utf-8") as file:
        dataset = file.readlines()
        print(f'Loaded {len(dataset)} entries')
    return dataset