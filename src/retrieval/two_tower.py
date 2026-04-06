import torch
import torch.nn as nn


# ── User Tower ────────────────────────────────────────────
class UserTower(nn.Module):
    def __init__(self, num_users, embedding_dim=64):
        super(UserTower, self).__init__()

        # Embedding table
        # Converts user index (number) into a vector
        # num_users rows, embedding_dim columns
        # All start random, get updated during training
        self.embedding = nn.Embedding(num_users, embedding_dim)

        # Neural network layers
        # Transforms embedding into final user vector
        self.network = nn.Sequential(
            # Layer 1: expand to learn more patterns
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),      # turn off 30% of neurons randomly

            # Layer 2: compress what we learned
            nn.Linear(128, 64),
            nn.ReLU(),

            # Layer 3: final output vector
            nn.Linear(64, 32)
        )

    def forward(self, user_idx):
        # Step 1: look up user embedding from table
        x = self.embedding(user_idx)

        # Step 2: pass through neural network
        x = self.network(x)

        # Step 3: normalize to unit length
        # forces every vector to have length = 1
        # makes dot product = cosine similarity
        x = nn.functional.normalize(x, p=2, dim=1)
        return x


# ── Item Tower ────────────────────────────────────────────
class ItemTower(nn.Module):
    def __init__(self, num_items, embedding_dim=64):
        super(ItemTower, self).__init__()

        # Same structure as User Tower
        # But learns about items instead of users
        self.embedding = nn.Embedding(num_items, embedding_dim)

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 32)
        )

    def forward(self, item_idx):
        # Step 1: look up item embedding from table
        x = self.embedding(item_idx)

        # Step 2: pass through neural network
        x = self.network(x)

        # Step 3: normalize to unit length
        x = nn.functional.normalize(x, p=2, dim=1)
        return x


# ── Two Tower Model ───────────────────────────────────────
class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64):
        super(TwoTowerModel, self).__init__()

        # Combine both towers into one model
        self.user_tower = UserTower(num_users, embedding_dim)
        self.item_tower = ItemTower(num_items, embedding_dim)

    def forward(self, user_idx, item_idx):
        # Get user vector from User Tower
        user_vec = self.user_tower(user_idx)

        # Get item vector from Item Tower
        item_vec = self.item_tower(item_idx)

        # Dot product = similarity score
        # high score = user likely to interact with item
        # low score  = user unlikely to interact with item
        score = (user_vec * item_vec).sum(dim=1)
        return score

    def get_user_embedding(self, user_idx):
        # Used in serving — get just the user vector
        return self.user_tower(user_idx)

    def get_item_embedding(self, item_idx):
        # Used to build FAISS index — get just the item vector
        return self.item_tower(item_idx)


if __name__ == "__main__":
    # Quick sanity test
    model = TwoTowerModel(num_users=22220, num_items=24135)

    # Fake batch of 4 user-item pairs
    user_idx = torch.tensor([0, 1, 2, 3])
    item_idx = torch.tensor([10, 20, 30, 40])

    scores = model(user_idx, item_idx)
    print("Scores shape:", scores.shape)
    # Expected: torch.Size([4])

    print("Sample scores:", scores.detach().numpy())
    # Random numbers — model not trained yet

    print("User vector shape:", model.get_user_embedding(user_idx).shape)
    # Expected: torch.Size([4, 32])

    print("Item vector shape:", model.get_item_embedding(item_idx).shape)
    # Expected: torch.Size([4, 32])