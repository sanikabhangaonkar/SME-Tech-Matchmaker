import numpy as np


# Step 1: Dot product calculation
def calculate_scores(user_vector, software_matrix):

    scores = np.dot(software_matrix, user_vector)

    return scores


# Step 2: Cosine similarity calculation
def calculate_similarity(user_vector, software_matrix):

    similarities = []

    for software in software_matrix:

        dot_product = np.dot(user_vector, software)

        magnitude_software = np.linalg.norm(software)
        magnitude_user = np.linalg.norm(user_vector)

        similarity = dot_product / (magnitude_software * magnitude_user)

        similarities.append(similarity)

    return similarities


# Step 3: Probability normalization
def calculate_probabilities(scores):

    total_score = np.sum(scores)

    probabilities = scores / total_score

    return probabilities


# Step 4: Find best recommendation
def get_best_recommendation(probabilities, similarities, software_names):

    best_index = np.argmax(probabilities)

    best_software = software_names[best_index]

    best_probability = probabilities[best_index] * 100

    best_similarity = similarities[best_index]

    return best_software, best_probability, best_similarity
