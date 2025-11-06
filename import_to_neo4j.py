import json
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    print("Neo4j driver not available. Will only process JSON data.")
    NEO4J_AVAILABLE = False

class KnowledgeGraphImporter:
    def __init__(self, uri, user, password):
        if NEO4J_AVAILABLE:
            from neo4j import GraphDatabase
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
        else:
            self.driver = None
    
    def close(self):
        if self.driver:
            self.driver.close()
    
    def clear_database(self):
        """Clear all nodes and relationships in the database"""
        if not self.driver:
            print("Neo4j driver not available, skipping database clear")
            return
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
    
    def import_graph_data(self, file_path):
        """Import data from JSON file to Neo4j"""
        if not self.driver:
            print(f"Neo4j driver not available, processing {file_path} without database import")
            return
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        with self.driver.session() as session:
            # Create nodes
            for item in data.get('@graph', []):
                self._create_node(session, item)
            
            # Create relationships
            for item in data.get('@graph', []):
                self._create_relationships(session, item, data.get('@graph', []))
    
    def _create_node(self, session, item):
        """Create a node based on the item data"""
        node_id = item.get('@id', '')
        node_type = item.get('@type', '').replace('ccir:', '')
        
        if not node_id or not node_type:
            return
        
        # Extract properties (remove @id and @type)
        properties = {k.replace('ccir:', ''): v for k, v in item.items() 
                     if not k.startswith('@') and not isinstance(v, list)}
        
        # Handle special properties
        if 'complaintNumber' in properties:
            properties['id'] = properties['complaintNumber']
        elif 'name' in properties:
            properties['id'] = properties['name']
        else:
            properties['id'] = node_id.split(':')[-1] if ':' in node_id else node_id
        
        # Create Cypher query
        props_str = ', '.join([f'{k}: ${k}' for k in properties.keys()])
        query = f"MERGE (n:{node_type} {{id: $id}}) SET n += {{{props_str}}}"
        
        session.run(query, **properties)
    
    def _create_relationships(self, session, item, all_items):
        """Create relationships for the item"""
        node_id = item.get('@id', '')
        node_type = item.get('@type', '').replace('ccir:', '')
        
        if not node_id:
            return
        
        # Create REPORTED relationship (complaint -> person)
        if node_type == 'CustomerComplaint' and 'receivedBy' in item:
            person_id = item['receivedBy'].replace('ccir:', '')
            complaint_id = item.get('complaintNumber', node_id.split(':')[-1])
            session.run("""
                MATCH (c:CustomerComplaint {id: $complaint_id})
                MATCH (p:Person {id: $person_id})
                MERGE (c)-[:REPORTED_BY]->(p)
                """, complaint_id=complaint_id, person_id=person_id)
        
        # Create ABOUT relationship (complaint -> product)
        if node_type == 'CustomerComplaint' and 'product' in item:
            product_id = item['product'].replace('ccir:', '')
            complaint_id = item.get('complaintNumber', node_id.split(':')[-1])
            session.run("""
                MATCH (c:CustomerComplaint {id: $complaint_id})
                MATCH (p:Product {id: $product_id})
                MERGE (c)-[:ABOUT]->(p)
                """, complaint_id=complaint_id, product_id=product_id)
        
        # Create ASSIGNED_TO relationship (action -> person)
        if node_type in ['CorrectiveAction', 'PreventiveAction'] and 'owner' in item:
            owner_id = item['owner'].replace('ccir:', '')
            action_id = node_id.split(':')[-1]
            session.run(f"""
                MATCH (a:{node_type} {{id: $action_id}})
                MATCH (p:Person {{id: $owner_id}})
                MERGE (a)-[:ASSIGNED_TO]->(p)
                """, action_id=action_id, owner_id=owner_id)
        
        # Create IDENTIFIED relationship (complaint -> root cause)
        if node_type == 'RootCause' and 'complaint' in item:
            complaint_ref = item['complaint'].replace('ccir:', '')
            cause_id = node_id.split(':')[-1]
            session.run("""
                MATCH (c:CustomerComplaint {id: $complaint_id})
                MATCH (r:RootCause {id: $cause_id})
                MERGE (c)-[:HAS_ROOT_CAUSE]->(r)
                """, complaint_id=complaint_ref, cause_id=cause_id)

def main():
    # Neo4j connection details (update these with your actual credentials)
    uri = "bolt://localhost:7687"
    user = "neo4j"
    password = "password"  # Change this to your actual password
    
    importer = KnowledgeGraphImporter(uri, user, password)
    
    try:
        # Clear existing data
        print("Clearing database...")
        importer.clear_database()
        
        # Import data from both JSON files
        print("Importing graph1_sample.json...")
        importer.import_graph_data("graph1_sample.json")
        
        print("Importing graph2_sample.json...")
        importer.import_graph_data("graph2_sample.json")
        
        print("Data import completed successfully!")
        
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        importer.close()

if __name__ == "__main__":
    main()