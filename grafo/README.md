# Knowledge graph export

`exportar_tripletas_neo4j.py` exports to CSV the ADR–SOC–frequency triplets
stored in the Neo4j database of the FarmaTox application. It produced
`farmatox_grafo_tripletas.csv.gz`, the triplets of the first version of the
graph, published on Zenodo (`python ../descargar_datos.py --solo grafo`).

In the graph each record is a chain of relations

    (Reaccion_adversa)-[REACCION_ADVERSA_DE]->(Frecuencia)-[FRECUENCIA_DE]->(Trastorno)
        -[TRASTORNO_DE]->(Principio_activo)-[PRINCIPIO_ACTIVO_DE]->(Medicamento)

whose intermediate nodes are shared by all medicines, so a record cannot be
followed node by node. The script reads the four relation tables, joins them by
the UUIDs that each `REACCION_ADVERSA_DE` relation carries, and checks every
record (column `cadena_ok`). It only reads from the database.

```bash
pip install neo4j pandas
python exportar_tripletas_neo4j.py [output.csv]   # default: ./tripletas_farmatox.csv
```

It expects a Neo4j 5 server with the graph loaded at `bolt://localhost:7687`
and authentication disabled. The database dump itself is not distributed.

The second version of the graph is built from the Llama 3.3 70B extraction
(`../ablacion_B1_B4/regenerar_grafo_70b.py`; results on Zenodo,
`python ../descargar_datos.py --solo 70b`).
