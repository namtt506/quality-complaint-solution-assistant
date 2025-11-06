@echo off
echo Starting Neo4j Docker container...
docker run --rm -d --name neo4j-db -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest
echo Neo4j is starting...
echo.
echo Once started, you can access:
echo Browser: http://localhost:7474
echo Bolt: bolt://localhost:7687
echo Username: neo4j
echo Password: password
echo.
echo Press any key to continue...
pause >nul