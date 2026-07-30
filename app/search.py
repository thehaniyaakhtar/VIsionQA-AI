def search(embedding, top_k=3):

    vector = embedding.cpu().numpy().astype(np.float32)

    vector = np.expand_dims(
        vector,
        axis=0
    )

    scores, indices = index.search(
        vector,
        top_k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:
            continue

        results.append(
            {
                "filename": metadata[idx],
                "similarity": float(score)
            }
        )

    return results