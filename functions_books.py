# functions_books.py
# Copy of functions.py from Tutorial 8. Only the column names were changed:
# movieId -> book_id, genres -> authors, movies -> books. The logic is the same.
# For Content based filtering
import pandas as pd                          # For DataFrame operations
import numpy as np                           # For numerical operations (optional here but useful)

def recommend_content_based(title, top_n, books, book_idx, content_sim):   # Function definition with inputs
    if title not in book_idx:                                               # Check if book exists
        raise ValueError(f"Book '{title}' not found.")                      # Raise error if not found

    idx = book_idx[title]                                                   # Get index of selected book

    sim_scores = [(i, score) for i, score in enumerate(content_sim[idx]) if i != idx]  # Get similarity scores and remove the selected book
    sim_scores = sorted(sim_scores, key=lambda x: (-round(float(x[1]), 12), x[0]))      # Sort by rounded similarity, then index for deterministic ties

    sim_scores = sim_scores[:top_n]                                          # Take top N after removing the selected book

    book_indices = [i for i, score in sim_scores]                           # Extract indices
    scores = [round(float(score), 12) for i, score in sim_scores]             # Extract rounded scores for reproducible output

    recs = books.iloc[book_indices][["book_id", "title", "authors"]].copy() # Get book details
    recs["similarity_score"] = scores                                        # Add similarity scores

    return recs.reset_index(drop=True)                                       # Return result

# For User - User Collaboration

def recommend_user_user(user_id, user_item, user_sim_df, books, top_n = 10, min_sim = 0.05):   # Function for user-user collaborative filtering
    
    if user_id not in user_item.index:                                                      # Check if user exists in dataset
        raise ValueError(f"User {user_id} not found.")                                      # Raise error if user not found

    # Users similar to target user
    sims = user_sim_df.loc[user_id].drop(user_id, errors="ignore").round(12)                # Get similarity scores, remove self, and normalize tiny float differences
    sims = sims[sims > min_sim].sort_values(ascending=False, kind="mergesort")              # Keep users above threshold and preserve deterministic order for ties

    if sims.empty:                                                                          # If no similar users found
        return pd.DataFrame(columns=["book_id", "title", "authors", "predicted_rating"])     # Return empty DataFrame

    target_ratings = user_item.loc[user_id]                                                 # Get ratings of the target user
    unseen_books = target_ratings[target_ratings.isna()].index                             # Find books the user has not rated

    predictions = {}                                                                        # Dictionary to store predicted ratings

    for book_id in unseen_books:                                                          # Loop through each unseen book
        neighbor_ratings = user_item.loc[sims.index, book_id].dropna()                     # Get ratings from similar users for this book
        
        if len(neighbor_ratings) == 0:                                                      # If no similar users rated it
            continue                                                                        # Skip this book

        aligned_sims = sims.loc[neighbor_ratings.index]                                     # Match similarity scores with users who rated
        denom = aligned_sims.abs().sum()                                                    # Sum of similarity values (denominator)
        
        if denom == 0:                                                                      # Avoid division by zero
            continue                                                                        # Skip this book

        pred = np.dot(neighbor_ratings.values, aligned_sims.values) / denom                 # Weighted average prediction
        predictions[book_id] = round(float(pred), 12)                                      # Store a rounded prediction for reproducible ranking

    if len(predictions) == 0:                                                               # If no predictions generated
        return pd.DataFrame(columns=["book_id", "title", "authors", "predicted_rating"])     # Return empty DataFrame

    recs = (
        pd.DataFrame(predictions.items(), columns=["book_id", "predicted_rating"])         # Convert predictions dict to DataFrame
        .sort_values(["predicted_rating", "book_id"], ascending=[False, True])             # Sort by rating, then book_id for deterministic ties
        .head(top_n)                                                                       # Select top N recommendations
    )

    recs = recs.merge(                                                                     # Add book details
        books[["book_id", "title", "authors"]],
        on="book_id",
        how="left"
    )

    return recs[["book_id", "title", "authors", "predicted_rating"]].reset_index(drop = True)  # Return final result


# Item-item collaborative Filtering

def recommend_item_item(user_id, user_item, item_sim_df, books, top_n = 10, min_user_rating = 4.0):   # Define item-item collaborative filtering function
    
    if user_id not in user_item.index:                                                                 # Check whether the given user exists
        raise ValueError(f"User {user_id} not found.")                                                 # Raise an error if user does not exist

    user_ratings = user_item.loc[user_id].dropna()                                                     # Get all ratings given by the target user

    liked_items = user_ratings[user_ratings >= min_user_rating]                                        # Keep only books rated at or above the threshold
    unseen_items = user_item.loc[user_id][user_item.loc[user_id].isna()].index                         # Find books the user has not rated yet

    if len(liked_items) == 0:                                                                          # If no liked items exist
        return pd.DataFrame(columns = ["book_id", "title", "authors", "predicted_rating"])              # Return empty DataFrame

    scores = {}                                                                                        # Create dictionary to store predicted scores

    for candidate in unseen_items:                                                                     # Loop through each unseen book
        sim_sum = 0.0                                                                                  # Store total similarity for the candidate book
        weighted_sum = 0.0                                                                             # Store weighted sum of similarity × rating

        for liked_book, rating in liked_items.items():                                                # Loop through books the user already liked
            
            if candidate not in item_sim_df.index or liked_book not in item_sim_df.columns:           # Check if book IDs exist in similarity matrix
                continue                                                                               # Skip if not present

            sim = round(float(item_sim_df.loc[candidate, liked_book]), 12)                            # Get rounded similarity for reproducible calculations
            
            if sim <= 0:                                                                               # Ignore zero or negative similarity
                continue                                                                               # Skip to the next liked book

            weighted_sum += sim * rating                                                               # Add weighted contribution to total
            sim_sum += sim                                                                             # Add similarity to similarity total

        if sim_sum > 0:                                                                                # Check that denominator is not zero
            scores[candidate] = round(float(weighted_sum / sim_sum), 12)                               # Compute a rounded predicted score

    if len(scores) == 0:                                                                               # If no scores were generated
        return pd.DataFrame(columns = ["book_id", "title", "authors", "predicted_rating"])              # Return empty DataFrame

    recs = (                                                                                           # Start building recommendations DataFrame
        pd.DataFrame(scores.items(), columns = ["book_id", "predicted_rating"])                        # Convert scores dictionary into DataFrame
        .sort_values(["predicted_rating", "book_id"], ascending = [False, True])                       # Sort by rating, then book_id for deterministic ties
        .head(top_n)                                                                                   # Keep only top N recommendations
    )

    recs = recs.merge(books[["book_id", "title", "authors"]], on = "book_id", how = "left")            # Merge with book details

    return recs[["book_id", "title", "authors", "predicted_rating"]].reset_index(drop = True)           # Return final recommendations