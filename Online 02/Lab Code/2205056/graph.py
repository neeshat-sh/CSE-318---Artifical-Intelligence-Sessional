class Graph:
    def __init__(self, n: int, edge_list: list):
        self.n = n  # number of vertices
        self.edge_list = edge_list
        self.adjacency_list = self._build_adjacency_list()
        # self.degrees = [len(neighbors) for neighbors in self.adjacency_list]  # index 0 unused, matches 1-based convention
    
    def _build_adjacency_list(self) -> list:
        adjacency_list = [[] for _ in range(self.n + 1)] # 1-based indexing
        for edge in self.edge_list:
            u, v, w = edge
            adjacency_list[u].append((v, w))
            adjacency_list[v].append((u, w))
            
        return adjacency_list
        
    
def read_graph(path: str) -> Graph:
    edge_list = []
    with open(path, "r") as f:
        line = f.readline()
        n, m = line.split()
        n, m = int(n), int(m)
        for _ in range (m):
            line = f.readline()
            u, v, w = line.split()
            u, v, w = int(u), int(v), int(w)
            edge_list.append((u, v, w))
    
    return Graph(n, edge_list)   



     

