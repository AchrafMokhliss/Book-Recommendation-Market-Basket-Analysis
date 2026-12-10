import pandas as pd

# ECLAT IMPLEMENTATION
def eclat(basket_bool_df: pd.DataFrame, min_support: float = 0.01):
    """
    Vertical ECLAT miner.
    Returns a DataFrame with columns ['support', 'itemsets'] like mlxtend.apriori.
    """
    # Convert to vertical TID-lists: item -> set of transaction ids
    # We'll use integer index positions as TIDs for memory efficiency
    tids = list(range(basket_bool_df.shape[0]))
    columns = list(basket_bool_df.columns)

    # Map each item to the set of TIDs where it's present (==1)
    item_tid = {}
    for col in columns:
        # numpy where is fast; we convert to set of row indices where value==1
        present = set(basket_bool_df.index[basket_bool_df[col] == 1])
        if present:
            item_tid[col] = present

    n_transactions = basket_bool_df.shape[0]
    min_count = max(1, int(min_support * n_transactions))

    # Filter singletons by support
    L1 = []
    for item, tids_set in item_tid.items():
        sup_count = len(tids_set)
        if sup_count >= min_count:
            L1.append((frozenset([item]), tids_set))

    # Sort deterministically (optional, helps reproducibility)
    L1.sort(key=lambda x: (len(x[1]), next(iter(x[0]))))

    frequent = []  # list of (frozenset(items), support_float)

    # Add singletons
    for items, tids_set in L1:
        frequent.append((items, len(tids_set) / n_transactions))

    # Recursive depth-first ECLAT
    def recursive_eclat(prefix_items, prefix_tids, candidates, start_idx):
        for i in range(start_idx, len(candidates)):
            item_i, tids_i = candidates[i]
            # Intersect TIDs
            new_tids = prefix_tids & tids_i if prefix_items else tids_i
            sup_count = len(new_tids)
            if sup_count >= min_count:
                new_items = (prefix_items | frozenset([item_i])) if prefix_items else frozenset([item_i])
                frequent.append((new_items, sup_count / n_transactions))

                # Build next candidate list by intersecting with following items
                next_cands = []
                for j in range(i + 1, len(candidates)):
                    item_j, tids_j = candidates[j]
                    inter = new_tids & tids_j
                    if len(inter) >= min_count:
                        next_cands.append((item_j, inter))

                if next_cands:
                    # Sort next candidates by support ascending to prune earlier (heuristic)
                    next_cands.sort(key=lambda x: len(x[1]))
                    recursive_eclat(new_items, new_tids, next_cands, 0)

    # Prepare candidate list as tuples (item_name, tids_set)
    cand_list = [(next(iter(items)), tids_set) for items, tids_set in L1]
    # Sort by increasing support to find tight intersections earlier
    cand_list.sort(key=lambda x: len(x[1]))

    recursive_eclat(frozenset(), set(), cand_list, 0)

    # Deduplicate (can happen due to recursion overlap on singletons)
    # Keep the max support if duplicates occur (shouldn't, but safe)
    seen = {}
    for items, sup in frequent:
        if items not in seen or sup > seen[items]:
            seen[items] = sup

    # Build the mlxtend-compatible DataFrame
    out = pd.DataFrame({
        'support': list(seen.values()),
        'itemsets': list(seen.keys())
    })
    # (Optional) sort for readability
    out = out.sort_values(['support', 'itemsets'], ascending=[False, True]).reset_index(drop=True)
    return out