"""Read static road geometry (WKT) from a tobm *_scenery.owl file."""
import xml.etree.ElementTree as ET

from shapely import wkt

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
GEO = "{http://www.opengis.net/ont/geosparql#}"


def load_scenery(path):
    """Return {individual_name: (class_name, shapely_geometry)}."""
    root = ET.parse(path).getroot()
    geometries, refs = {}, {}
    for el in root:
        about = el.get(RDF + "about", "")
        cls = el.tag.split("}")[1]
        if cls == "Geometry":
            text = el.find(GEO + "asWKT")
            if text is not None:
                geometries[about] = wkt.loads(text.text)
        else:
            ref = el.find(GEO + "hasGeometry")
            if ref is not None:
                refs[about.split("#")[-1]] = (cls, ref.get(RDF + "resource"))
    return {name: (cls, geometries[g]) for name, (cls, g) in refs.items() if g in geometries}
