import json
from neo4j import GraphDatabase

class Neo4jTester:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def test_connection(self):
        """Test connection to Neo4j database"""
        try:
            with self.driver.session() as session:
                result = session.run("RETURN 'Connection successful' as message")
                record = result.single()
                return record["message"]
        except Exception as e:
            return f"Connection failed: {e}"
    
    def count_nodes(self):
        """Count nodes in the database"""
        try:
            with self.driver.session() as session:
                result = session.run("MATCH (n) RETURN count(n) as count")
                record = result.single()
                return record["count"]
        except Exception as e:
            return f"Error counting nodes: {e}"
    
    def count_relationships(self):
        """Count relationships in the database"""
        try:
            with self.driver.session() as session:
                result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
                record = result.single()
                return record["count"]
        except Exception as e:
            return f"Error counting relationships: {e}"
    
    def get_node_types(self):
        """Get all node types in the database"""
        try:
            with self.driver.session() as session:
                result = session.run("MATCH (n) RETURN DISTINCT labels(n) as nodeType")
                return [record["nodeType"][0] for record in result]
        except Exception as e:
            return f"Error getting node types: {e}"
    
    def get_sample_data(self):
        """Get sample nodes and relationships"""
        try:
            with self.driver.session() as session:
                # Get sample nodes
                nodes_result = session.run("MATCH (n) RETURN n LIMIT 5")
                nodes = []
                for record in nodes_result:
                    node = record["n"]
                    nodes.append({
                        "id": node.id,
                        "labels": list(node.labels),
                        "properties": dict(node)
                    })
                
                # Get sample relationships
                rels_result = session.run("MATCH ()-[r]->() RETURN r LIMIT 5")
                relationships = []
                for record in rels_result:
                    rel = record["r"]
                    relationships.append({
                        "id": rel.id,
                        "type": rel.type,
                        "properties": dict(rel)
                    })
                
                return {"nodes": nodes, "relationships": relationships}
        except Exception as e:
            return f"Error getting sample data: {e}"

def main():
    # Neo4j connection details
    uri = "bolt://localhost:7687"
    user = "neo4j"
    password = "password"
    
    tester = Neo4jTester(uri, user, password)
    
    try:
        # Test connection
        print("Testing Neo4j connection...")
        connection_result = tester.test_connection()
        print(f"Connection test: {connection_result}")
        
        if "failed" in connection_result:
            return
        
        # Count nodes
        print("\nCounting nodes...")
        node_count = tester.count_nodes()
        print(f"Node count: {node_count}")
        
        # Count relationships
        print("\nCounting relationships...")
        rel_count = tester.count_relationships()
        print(f"Relationship count: {rel_count}")
        
        # Get node types
        print("\nGetting node types...")
        node_types = tester.get_node_types()
        print(f"Node types: {node_types}")
        
        # Get sample data
        print("\nGetting sample data...")
        sample_data = tester.get_sample_data()
        if isinstance(sample_data, dict):
            print("Sample nodes:")
            for node in sample_data["nodes"]:
                print(f"  - ID: {node['id']}, Labels: {node['labels']}, Properties: {node['properties']}")
            
            print("Sample relationships:")
            for rel in sample_data["relationships"]:
                print(f"  - ID: {rel['id']}, Type: {rel['type']}, Properties: {rel['properties']}")
        else:
            print(sample_data)
        
        print("\nNeo4j database test completed successfully!")
        
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        tester.close()

if __name__ == "__main__":
    main()