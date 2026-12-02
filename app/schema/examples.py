"""Schémas d'exemple : e-commerce (Customers, Orders, Products, OrderItems)."""
from __future__ import annotations

from .model import Attribute as A
from .model import Concept, Entity, Position, Relationship, Schema


def ecommerce_schema(version: int = 1) -> Schema:
    s = Schema(
        name="ecommerce", version=version,
        description="Boutique en ligne : clients, commandes, produits et lignes de commande",
        entities=[
            Entity(name="Customers", display_name="Clients", aliases=["client", "clients", "acheteur", "customer"],
                   position=Position(x=40, y=40), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="name", type="TEXT", nullable=False, display_name="Nom", aliases=["nom", "name"],
                  semantic_type="PERSON"),
                A(name="email", type="TEXT", unique=True, display_name="Courriel", aliases=["mail", "e-mail", "courriel"]),
                A(name="city", type="TEXT", display_name="Ville", aliases=["ville", "habitent", "habite", "habiter", "city"],
                  semantic_type="CITY", examples=["Paris", "Bordeaux", "Lyon", "Marseille", "Toulouse"]),
                A(name="age", type="INTEGER", display_name="Âge", aliases=["âge", "ans"]),
                A(name="created_at", type="DATE", display_name="Date d'inscription",
                  aliases=["inscription", "inscrit", "inscrits"]),
            ]),
            Entity(name="Orders", display_name="Commandes", aliases=["commande", "commandes", "achat", "achats", "order"],
                   position=Position(x=400, y=40), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="customer_id", type="INTEGER", nullable=False),
                A(name="status", type="TEXT", nullable=False, display_name="Statut", aliases=["statut", "état"],
                  examples=["pending", "paid", "shipped", "cancelled"]),
                A(name="total", type="FLOAT", display_name="Montant",
                  aliases=["montant", "montant total", "total", "prix total", "amount"], semantic_type="MONEY",
                  unit="EUR"),
                A(name="ordered_at", type="DATETIME", display_name="Date de commande",
                  aliases=["date", "passée", "passées", "passé", "commandé", "ordered"], semantic_type="DATE"),
            ]),
            Entity(name="Products", display_name="Produits", aliases=["produit", "produits", "article", "articles", "product"],
                   position=Position(x=40, y=330), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="name", type="TEXT", nullable=False, display_name="Nom", aliases=["nom", "name"]),
                A(name="category", type="TEXT", display_name="Catégorie", aliases=["catégorie", "categorie", "rayon"],
                  examples=["books", "toys", "food"]),
                A(name="price", type="FLOAT", nullable=False, display_name="Prix", aliases=["prix", "tarif", "coûtent", "coûte"],
                  semantic_type="MONEY", unit="EUR"),
                A(name="in_stock", type="BOOLEAN", display_name="En stock", aliases=["stock", "disponible"]),
                A(name="weight", type="FLOAT", display_name="Poids", aliases=["poids", "masse", "pèsent", "pèse", "weight"],
                  semantic_type="QUANTITY", unit="kg"),
            ]),
            Entity(name="OrderItems", display_name="Lignes de commande", aliases=["ligne", "lignes", "ligne de commande"],
                   position=Position(x=400, y=330), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="order_id", type="INTEGER", nullable=False),
                A(name="product_id", type="INTEGER", nullable=False),
                A(name="quantity", type="INTEGER", nullable=False, display_name="Quantité", aliases=["quantité", "quantite"]),
            ]),
        ],
        relationships=[
            Relationship(name="customer_orders", source="Orders", source_attribute="customer_id",
                         target="Customers", target_attribute="id"),
            Relationship(name="order_items", source="OrderItems", source_attribute="order_id",
                         target="Orders", target_attribute="id", on_delete="CASCADE"),
            Relationship(name="item_product", source="OrderItems", source_attribute="product_id",
                         target="Products", target_attribute="id"),
        ],
        concepts=[
            Concept(name="revenue", display_name="Chiffre d'affaires", aliases=["chiffre d'affaires", "ca", "revenue"],
                    kind="aggregation", definition="SUM(Orders.total)", tables=["Orders"],
                    description="Somme des montants de commandes : une agrégation, pas une colonne"),
            Concept(name="line_amount", display_name="Montant de ligne", aliases=["montant de ligne"],
                    kind="expression", definition="OrderItems.quantity * Products.price",
                    tables=["OrderItems", "Products"]),
        ],
    )
    return s


def library_schema(version: int = 1) -> Schema:
    """Second schéma (bibliothèque) : noms, alias et topologie distincts de l'e-commerce, pour mesurer la
    généralisation à un schéma jamais vu à l'entraînement."""
    return Schema(
        name="library", version=version, description="Bibliothèque : adhérents, ouvrages et emprunts",
        entities=[
            Entity(name="Members", display_name="Adhérents", aliases=["adhérent", "adhérents", "membre", "membres"],
                   position=Position(x=40, y=40), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="name", type="TEXT", nullable=False, display_name="Nom", aliases=["nom"], semantic_type="PERSON"),
                A(name="city", type="TEXT", display_name="Ville", aliases=["ville", "habitent", "habite"],
                  semantic_type="CITY", examples=["Nantes", "Lille", "Rennes", "Dijon", "Brest"]),
                A(name="age", type="INTEGER", display_name="Âge", aliases=["âge", "ans"]),
                A(name="joined_at", type="DATE", display_name="Date d'adhésion",
                  aliases=["adhésion", "inscrit", "inscrits", "inscription"]),
            ]),
            Entity(name="Books", display_name="Ouvrages", aliases=["ouvrage", "ouvrages", "bouquin", "bouquins"],
                   position=Position(x=400, y=40), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="title", type="TEXT", nullable=False, display_name="Titre", aliases=["titre", "titres"]),
                A(name="genre", type="TEXT", display_name="Genre", aliases=["genre", "genres", "catégorie"],
                  examples=["roman", "poésie", "histoire", "science"]),
                A(name="pages", type="INTEGER", display_name="Pages", aliases=["pages", "page"]),
                A(name="price", type="FLOAT", nullable=False, display_name="Prix", aliases=["prix", "valent", "coûtent"],
                  semantic_type="MONEY", unit="EUR"),
                A(name="published_at", type="DATE", display_name="Date de publication",
                  aliases=["publication", "publié", "publiés", "paru", "parus"]),
            ]),
            Entity(name="Loans", display_name="Emprunts", aliases=["emprunt", "emprunts", "prêt", "prêts"],
                   position=Position(x=220, y=300), attributes=[
                A(name="id", type="INTEGER", primary_key=True, nullable=False),
                A(name="member_id", type="INTEGER", nullable=False),
                A(name="book_id", type="INTEGER", nullable=False),
                A(name="loaned_at", type="DATETIME", display_name="Date d'emprunt",
                  aliases=["emprunté", "empruntés", "date d'emprunt"], semantic_type="DATE"),
                A(name="fee", type="FLOAT", display_name="Pénalité", aliases=["pénalité", "pénalités", "amende", "amendes"],
                  semantic_type="MONEY", unit="EUR"),
            ]),
        ],
        relationships=[
            Relationship(name="member_loans", source="Loans", source_attribute="member_id", target="Members",
                         target_attribute="id"),
            Relationship(name="book_loans", source="Loans", source_attribute="book_id", target="Books",
                         target_attribute="id"),
        ],
    )


EXAMPLE_SCHEMAS = {"ecommerce": ecommerce_schema, "library": library_schema}
