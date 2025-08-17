import numpy as np

def get_random_centroids(X, k):
    '''
    Each centroid is a point in RGB space (color) in the image. 
    This function should randomly sample `k` different pixels from the input
    image as the initial centroids for the K-means algorithm.
    The selected `k` pixels should be sampled uniformly from all sets
    of `k` pixels in the image.
    Input: a single image of shape `(num_pixels, 3)` and `k`, the number of centroids. 
    Notice we are flattening the image to a two dimentional array.
    Output: Randomly chosen centroids of shape `(k,3)` as a numpy array.
    '''
    # Get the number of pixels in the image
    num_pixels = X.shape[0]
    
    # Randomly select k different indices from the range [0, num_pixels)
    # replace=False ensures we get k different pixels
    random_indices = np.random.choice(num_pixels, size=k, replace=False)
    
    # Return the k randomly selected pixels as centroids
    return X[random_indices]

def l_p_dist_from_centroids(X, centroids, p=2):
    '''
    Inputs: 
    A single image of shape (num_pixels, 3)
    The centroids of shape (k, 3)
    The parameter p for the L_p norm distance measure.

    Output: numpy array of shape `(k, num_pixels)`,
    in which entry [j,i] holds the distance of the i-th pixel from the j-th centroid.
    '''
    # Calculate pairwise differences between each pixel and each centroid
    diff = X[:, None, :] - centroids[None, :, :]
    
    # Calculate L_p norm and transpose to get (k, num_pixels) shape
    return np.linalg.norm(diff, ord=p, axis=2).T

def kmeans(X, k, p ,max_iter=100, epsilon=1e-8):
    """
    Inputs:
    - X: a single image of shape (num_pixels, 3).
    - k: number of centroids.
    - p: the parameter governing the L_p distance measure.
    - max_iter: the maximum number of iterations to perform.
    - epsilon: the threshold for convergence.

    Outputs:
    - The final centroids as a numpy array.
    - The final assignment of all pixels to the closest centroids as a numpy array.
    - The final WCS as a float.
    """
    cluster_assignments = []
    centroids = get_random_centroids(X, k)
    for i in range(max_iter):
        # Calculate the distances from each pixel to each centroid
        distances = l_p_dist_from_centroids(X, centroids, p)
        
        # Assign each pixel to the closest centroid
        cluster_assignments = np.argmin(distances, axis=0)
        
        # Update the centroids based on the mean of the assigned pixels
        new_centroids = np.array([X[cluster_assignments == i].mean(axis=0) for i in range(k)])
        
        # Check for convergence
        if np.allclose(centroids, new_centroids, atol=epsilon):
            break
        
        centroids = new_centroids

    WCS = np.sum(distances[cluster_assignments, np.arange(X.shape[0])])

    return centroids, cluster_assignments, WCS

def kmeans_pp(X, k, p ,max_iter=100, epsilon=1e-8):
    """
    The kmeans algorithm with alternative centroid initalization.
    Inputs:
    - X: a single image of shape (num_pixels, 3).
    - k: number of centroids.
    - p: the parameter governing the L_p distance measure.
    - max_iter: the maximum number of iterations to perform.
    - epsilon: the threshold for convergence.

    Outputs:
    - The final centroids as a numpy array.
    - The final assignment of all pixels to the closest centroids as a numpy array.
    - The final WCS as a float.
     """
    # K-means++ initialization
    num_pixels = X.shape[0]
    centroids = []
    
    # Step 1: Select first centroid uniformly at random
    first_centroid_idx = np.random.choice(num_pixels)
    centroids.append(X[first_centroid_idx])
    
    # Steps 2-4: Select remaining k-1 centroids
    for _ in range(k - 1):
        # Calculate distances to closest existing centroid
        distances_to_centroids = l_p_dist_from_centroids(X, np.array(centroids), p)
        min_distances = np.min(distances_to_centroids, axis=0)  # δ(i) for each pixel
        
        # Calculate probabilities proportional to squared distances
        squared_distances = min_distances ** 2
        probabilities = squared_distances / np.sum(squared_distances)
        
        # Select next centroid with probability proportional to squared distance
        next_centroid_idx = np.random.choice(num_pixels, p=probabilities)
        centroids.append(X[next_centroid_idx])
    
    centroids = np.array(centroids)
    
    # Run standard K-means with the initialized centroids
    cluster_assignments = []
    
    for i in range(max_iter):
        # Calculate the distances from each pixel to each centroid
        distances = l_p_dist_from_centroids(X, centroids, p)
        
        # Assign each pixel to the closest centroid
        cluster_assignments = np.argmin(distances, axis=0)
        
        # Update the centroids based on the mean of the assigned pixels
        new_centroids = np.array([X[cluster_assignments == i].mean(axis=0) for i in range(k)])
        
        # Check for convergence
        if np.allclose(centroids, new_centroids, atol=epsilon):
            break
        
        centroids = new_centroids

    WCS = np.sum(distances[cluster_assignments, np.arange(X.shape[0])])

    return centroids, cluster_assignments, WCS
