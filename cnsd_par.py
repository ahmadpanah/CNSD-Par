import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter
import random

# ==========================================
# Part 1: Data Simulation & Preprocessing
# (Corresponds to Section 4.1.1 & 4.1.2)
# ==========================================

class ContainerDataProcessor:
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.step_size = window_size // 2
        # Simulate a subset of the 400 system calls mentioned in the paper
        # Mapping syscall names to integers
        self.syscall_map = {
            'open': 1, 'read': 2, 'write': 3, 'close': 4, 'socket': 5, 
            'connect': 6, 'bind': 7, 'listen': 8, 'accept': 9, 'send': 10,
            'recv': 11, 'clone': 12, 'execve': 13, 'chdir': 14, 'getpid': 15
        }
        self.inv_map = {v: k for k, v in self.syscall_map.items()}

    def generate_mock_containers(self, n_containers=100):
        """
        Simulates container system calls. 
        In a real scenario, this comes from Sysdig logs.
        We create 3 types of behavior (Web, DB, Malicious) to simulate clustering.
        """
        data = []
        labels = []
        
        # Behavior profiles (probability distribution over syscalls)
        profile_web = ['open', 'read', 'send', 'socket', 'accept', 'recv']
        profile_db = ['open', 'read', 'write', 'close', 'socket', 'connect']
        profile_malicious = ['clone', 'execve', 'socket', 'connect', 'chdir'] # Suspicious patterns

        for i in range(n_containers):
            seq_len = 500
            sequence = []
            
            # Assign ground truth label for evaluation
            if i < n_containers // 3:
                label = 'Web'
                pool = profile_web
            elif i < 2 * n_containers // 3:
                label = 'DB'
                pool = profile_db
            else:
                label = 'Malicious'
                pool = profile_malicious

            # Generate sequence
            for _ in range(seq_len):
                sequence.append(random.choice(pool))
            
            data.append(sequence)
            labels.append(label)
            
        return data, labels

    def initial_doc_generation(self, sequences):
        """Step 1: Save raw sequences (Initial-doc)"""
        # In practice, this is just reading files. Here we return the list.
        return sequences

    def cut_doc_generation(self, initial_doc):
        """
        Step 2: Sliding window to create Cut-doc.
        Window size i=10, Step i/2=5.
        """
        cut_docs = []
        for seq in initial_doc:
            fragments = []
            for i in range(0, len(seq) - self.window_size + 1, self.step_size):
                window = seq[i : i + self.window_size]
                fragments.append(window)
            cut_docs.append(fragments)
        return cut_docs

    def cluster_doc_generation(self, cut_docs):
        """
        Step 3: Map string sequences to integer sequences (Cluster-doc).
        Also vectorizes them for the clustering algorithm.
        """
        # 1. Map to integers
        int_sequences = []
        for doc in cut_docs:
            int_doc = []
            for frag in doc:
                # Map syscall name to int, ignore unknown for mock
                mapped_frag = [self.syscall_map.get(name, 0) for name in frag]
                # Convert list of ints to a string "1 2 3..." for vectorizer
                int_doc.append(" ".join(map(str, mapped_frag)))
            int_sequences.append(int_doc)

        # 2. Vectorization: To use in clustering, we turn sequences into feature vectors.
        # We join fragments in a container to create a "document" for that container
        # and use CountVectorizer to get n-gram frequencies (here just unigrams of the mapped IDs).
        corpus = [" ".join(frag) for frag in int_sequences]
        
        vectorizer = CountVectorizer(tokenizer=lambda x: x.split(), lowercase=False)
        X = vectorizer.fit_transform(corpus)
        
        return X, int_sequences

# ==========================================
# Part 2: N-HCluster Algorithm
# (Corresponds to Section 4.1.3)
# ==========================================

class NHCluster:
    def __init__(self, max_domains_limit_M):
        self.M = max_domains_limit_M
        self.initial_threshold_m = 2
        self.increment_step_i = 10

    def fit(self, X):
        """
        Implements Algorithm 1: N-HCluster.
        Dynamically adjusts distance threshold until N <= M.
        """
        current_threshold = self.initial_threshold_m
        n_clusters = 0
        
        while True:
            # Standard Agglomerative Clustering
            # Note: distance_threshold requires affinity='euclidean' or 'cosine' usually.
            # Using linkage='average' as is common for document clustering.
            model = AgglomerativeClustering(
                n_clusters=None, 
                distance_threshold=current_threshold, 
                affinity='euclidean', 
                linkage='average'
            )
            
            try:
                labels = model.fit_predict(X.toarray()) # Convert sparse to dense for sklearn
                n_clusters = len(np.unique(labels))
                
                print(f"Threshold: {current_threshold}, Clusters Found: {n_clusters}")
                
                if n_clusters <= self.M:
                    print(f"Converged with {n_clusters} clusters <= Limit {self.M}")
                    return labels, model
                else:
                    current_threshold += self.increment_step_i
            except ValueError:
                # Handle case where threshold is too high (1 cluster)
                current_threshold += self.increment_step_i

# ==========================================
# Part 3: Purity Calculation
# (Corresponds to Section 5.1.2)
# ==========================================

def calculate_security_domain_purity(labels, true_labels):
    """
    Implements Eq 1 and Eq 2 from the paper.
    alpha = 0.7, beta = 0.3.
    """
    alpha = 0.7
    beta = 0.3
    n_total_classes = len(set(true_labels))
    
    cluster_ids = np.unique(labels)
    purities = []
    
    for cluster_id in cluster_ids:
        # Get indices of containers in this cluster
        indices = np.where(labels == cluster_id)[0]
        
        # Get true labels for these containers
        cluster_true_labels = [true_labels[i] for i in indices]
        total_in_cluster = len(cluster_true_labels)
        
        # Calculate Mi: Max count of a single class
        counts = Counter(cluster_true_labels)
        Mi = counts.most_common(1)[0][1]
        
        # Calculate impurities
        impurity_count = total_in_cluster - Mi
        K = len(counts) - 1 # Number of impurity categories (excluding the dominant one)
        
        # Case 1: If Mi >= |Ai| - Mi
        if Mi >= impurity_count:
            # Calculate Loss
            loss_quantity = alpha * (impurity_count / total_in_cluster)
            loss_category = beta * (K / (n_total_classes + K))
            
            p_ai = 1 - (loss_quantity + loss_category)
        else:
            # Case 2
            p_ai = Mi / total_in_cluster
            
        purities.append(p_ai)
        
    # Final Purity P(A)
    P_A = sum(purities) / len(purities)
    return P_A, purities

# ==========================================
# Part 4: Security Domain & Firewall Simulation
# (Corresponds to Section 4.2)
# ==========================================

class SecurityDomain:
    def __init__(self, domain_id, labels, true_labels, cluster_labels):
        self.id = domain_id
        # Get containers in this domain
        self.container_indices = np.where(cluster_labels == domain_id)[0]
        self.purity = None
        self.level = None
        
        # Calculate purity
        domain_true_labels = [true_labels[i] for i in self.container_indices]
        _, purities = calculate_security_domain_purity([domain_id]*len(domain_true_labels), domain_true_labels)
        self.purity = purities[0] * 100 # Convert to percentage
        
        # Assign Level (Table 2)
        if self.purity > 90:
            self.level = "High"
        elif 80 < self.purity <= 90:
            self.level = "Medium"
        else:
            self.level = "Low"

def simulate_firewall_trigger(source_domain, target_domain):
    """
    Implements Section 4.2.2: Firewall Triggering Mechanism.
    """
    levels = {"Low": 1, "Medium": 2, "High": 3}
    
    lvl_src = levels.get(source_domain.level, 0)
    lvl_tgt = levels.get(target_domain.level, 0)
    
    print(f"Checking connection: Domain {source_domain.id} ({source_domain.level}, Purity: {source_domain.purity:.1f}%) -> "
          f"Domain {target_domain.id} ({target_domain.level}, Purity: {target_domain.purity:.1f}%)")
    
    if lvl_src > lvl_tgt:
        print("  -> Action: Allowed (No additional trigger)")
    elif lvl_src == lvl_tgt:
        print("  -> Action: Allowed (Basic Firewall)")
    elif lvl_src < lvl_tgt:
        # Accessing higher security domain
        diff = lvl_tgt - lvl_src
        if diff == 1:
            print("  -> Action: TRAFFIC MONITORING Activated")
        elif diff >= 2:
            print("  -> Action: TRAFFIC MONITORING + INTRUSION DETECTION Activated")

# ==========================================
# Main Execution Flow
# ==========================================

if __name__ == "__main__":
    # 1. Setup
    print("--- CNSD-Par Implementation ---")
    print("Step 1: Data Generation and Preprocessing\n")
    
    # Configuration
    NUM_CONTAINERS = 150
    MAX_DOMAINS_M = 5 # Simulating network load limit (N <= M)
    
    processor = ContainerDataProcessor(window_size=10)
    
    # Generate Data
    raw_sequences, true_labels = processor.generate_mock_containers(NUM_CONTAINERS)
    
    # Process Data
    initial_docs = processor.initial_doc_generation(raw_sequences)
    cut_docs = processor.cut_doc_generation(initial_docs)
    X_cluster, int_sequences = processor.cluster_doc_generation(cut_docs)
    
    print(f"Generated {NUM_CONTAINERS} containers.")
    print(f"Data processed into Cluster-doc (Vectorized Shape: {X_cluster.shape}).\n")

    # 2. N-HClustering
    print("Step 2: N-HCluster Algorithm\n")
    nhcluster = NHCluster(max_domains_limit_M=MAX_DOMAINS_M)
    cluster_labels, model = nhcluster.fit(X_cluster)
    
    # 3. Evaluation
    print("\nStep 3: Evaluation (Purity)")
    avg_purity, domain_purities = calculate_security_domain_purity(cluster_labels, true_labels)
    print(f"Overall Security Domain Purity: {avg_purity:.2%}")
    
    # 4. Isolation Architecture Simulation
    print("\nStep 4: Security Domain & Firewall Simulation")
    domains = []
    unique_clusters = np.unique(cluster_labels)
    
    for cid in unique_clusters:
        d = SecurityDomain(cid, cluster_labels, true_labels, cluster_labels)
        domains.append(d)
        print(f"Domain ID: {d.id} | Purity: {d.purity:.2f}% | Level: {d.level}")
        
    # Simulate Access Attempts
    print("\n--- Simulating Inter-Domain Traffic ---")
    # Scenario 1: Low accessing High
    simulate_firewall_trigger(domains[2], domains[0]) 
    # Scenario 2: High accessing Low
    simulate_firewall_trigger(domains[0], domains[2])
    # Scenario 3: Medium accessing High
    # Assuming domain[1] is medium and domain[0] is high (indices vary by run, this is illustrative)
    if len(domains) >= 3:
         simulate_firewall_trigger(domains[1], domains[0])