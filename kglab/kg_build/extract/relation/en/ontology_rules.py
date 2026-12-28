"""Ontology-checked, pattern-based English relation extraction method."""

import logging

from kglab._shared import Language, Ontology
from kglab.kg_build.extract._base import Entity, RelationExtractorMethod, Triple
from kglab.kg_build.extract.local import statements

logger = logging.getLogger(__name__)


class OntologyRuleRelationExtractor(RelationExtractorMethod):
    """Report explicit ``works_at`` and ``founded`` statements between known entities.

    Uses the sentence patterns of :mod:`kglab.kg_build.extract.local`. A relation is
    returned only when the ontology declares its predicate for the entity types found
    in the sentence. Co-occurrence and matching types alone are not evidence, so other
    ontology predicates are never inferred. This text-only interface cannot see beyond
    *text*, which should start and end on sentence boundaries.
    """

    def __init__(
        self,
        ontology: Ontology,
        language: Language = Language.ENGLISH,
    ) -> None:
        self.ontology = ontology
        self.language = language
        self._signatures = {
            (domain, predicate, range_)
            for domain, range_, predicate, _ in ontology.get_relation_patterns()
        }

    def extract(
        self,
        text: str,
        entities: list[Entity],
        source_chunk_id: str = "",
    ) -> list[Triple]:
        named: dict[tuple[str, str], Entity] = {}
        for entity in entities:
            for name in (entity.name, *entity.aliases):
                # Entity methods may keep the period of "Acme Inc.", the patterns do not.
                named.setdefault((entity.label, name.casefold().rstrip(".")), entity)

        triples: list[Triple] = []
        for found in statements(text):
            subject = named.get(("PERSON", text[slice(*found.subject)].casefold()))
            object_ = named.get(("ORG", text[slice(*found.object)].casefold()))
            if subject is None or object_ is None:
                continue
            if (subject.label, found.predicate, object_.label) not in self._signatures:
                continue
            evidence = text[slice(*found.evidence)]
            triples.append((subject.id, found.predicate, object_.id, evidence, source_chunk_id))

        logger.debug("OntologyRuleRelationExtractor: found %d triples", len(triples))
        return triples
