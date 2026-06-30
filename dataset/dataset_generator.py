from sklearn.datasets import make_classification
from sklearn.datasets import make_circles
from sklearn.datasets import make_moons


# =================== ||  Generate a dataset || ====================
def generate_dataset(dataset_type):
    match dataset_type:
        case 'Linear':
            X,Y = make_classification(
                n_samples=400, 
                n_features=2,
                n_informative=2,
                n_redundant=0,
                n_classes=1, 
                n_clusters_per_class=1,
                random_state=42)

        case 'Binary':
            X,Y = make_classification(
                n_samples=400,
                n_features=2,
                n_informative=2,
                n_redundant=0,
                n_classes=2,
                n_clusters_per_class=1,
                random_state=92,
                class_sep=2.9
            ) 

        case 'Moon':
            X,Y = make_moons(
                n_samples=400,
                noise=0.1,
                random_state=42
            )

        case 'Circular':
            X,Y = make_circles(
                n_samples=400,
                noise=0.1,
                random_state=42
            )

    return (X,Y)

