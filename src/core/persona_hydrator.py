"""Persona hydration layer - enriches raw personas with psychographic data."""

import asyncio
import json
from typing import Dict, Any
from tqdm.asyncio import tqdm

from src.utils.schemas import RawPersona, EnrichedPersona
from src.api.gemini_client import gemini_client


# ---------------------------------------------------------------------------
# Fintech hydration prompt (India-default, country-injectable)
# ---------------------------------------------------------------------------

_FINTECH_HYDRATION_PROMPT_TEMPLATE = """You are an expert demographer analyzing consumer profiles for a fintech/insurance simulation.

Profile:
- Occupation: {occupation}
- Location: {district}, {state} ({zone})
- Age: {age}
- Sex: {sex}
- Education: {education_level}
- Language: {first_language}
- Professional background: {professional_persona}
- Cultural background: {cultural_background}

{country_context}

Task: Estimate the following attributes based on regional economic data and occupation.

Return ONLY valid JSON (no markdown, no explanation):
{{
    "purchasing_power_tier": "High|Mid|Low",
    "digital_literacy": 0-10,
    "primary_device": "Android|iPhone|Desktop|Feature Phone",
    "scam_vulnerability": "High|Low",
    "monthly_income_inr": <realistic number in local currency equivalent>,
    "financial_risk_tolerance": "High|Low",
    "family_size": <integer 1-10, typical household for this profile>,
    "existing_health_conditions": <true|false, based on age/occupation/lifestyle>,
    "employer_type": "startup|MNC|government|self_employed",
    "current_insurance": <true|false, whether they likely already have health insurance>,
    "emi_comfort": "comfortable|uncomfortable",
    "product_mental_model": "<2-3 sentence estimate of how this persona understands this type of financial/digital product: their prior experience, trust level, any misconceptions, and what they expect vs what they will actually encounter>",
    "behavioral_archetype": "The Skeptic|The Pragmatist|The Enthusiast|The Confused Novice"
}}

Guidelines:
- Urban tech workers = High digital literacy; Rural manual labor = Low digital literacy
- Age 18-30 = Higher digital literacy; Age 60+ = Lower digital literacy
- iPhone ownership is rare in India (<5% of population); more common in US/West
- Feature phones still common in rural areas
- Scam vulnerability HIGH if: Low education + Low literacy + Rural
- Risk tolerance HIGH if: Young + Mid-High income + Urban
- family_size: government/traditional occupations tend larger families (3-5), urban professionals smaller (2-3)
- existing_health_conditions: age 45+ or manual labor or stress jobs have higher probability
- employer_type: salaried professionals -> MNC/startup, govt jobs -> government, traders/farmers -> self_employed
- emi_comfort: comfortable if mid/high tier and stable income; else uncomfortable
- product_mental_model: ground in real behaviours — many users are cautious with new fintech (concern about data/fraud); urban professionals are aware but price-sensitive; rural users may lack prior exposure
- behavioral_archetype:
    "The Skeptic" = distrusts companies, needs multiple proof points, reads fine print, likely to drop off if unclear
    "The Pragmatist" = makes decisions based on affordability and practical value, not brand; compares plans carefully
    "The Enthusiast" = excited about benefits, quick decision-maker, upgrades to better plans, trusts the brand
    "The Confused Novice" = low digital literacy, overwhelmed by choices, long time on each screen, needs handholding
"""

_FINTECH_COUNTRY_CONTEXT_IN = """Country context (India):
- Income in INR; urban professionals earn ₹30K-₹2L/month; rural workers ₹8K-₹25K/month
- Government employees almost always have CGHS/ESI insurance; MNC employees often have group cover; self_employed rarely do
- A "Farmer" in Punjab (mechanized farming) = High tier; A "Farmer" in Bihar (subsistence) = Low tier
"""

_FINTECH_COUNTRY_CONTEXT_US = """Country context (United States):
- Income in USD; monthly income range $2,500-$15,000/month for typical working adults
- Map monthly_income_inr to USD equivalent (multiply by ~83 for rough INR-equivalent display, or set a USD-range integer)
- Most US adults have some insurance (employer-provided, ACA marketplace, or Medicaid)
- Urban/suburban = high digital literacy; rural = moderate
- Credit cards and EMI equivalents (installment plans) are widely used
"""

_FINTECH_ENRICHED_KEYS = {
    "purchasing_power_tier", "digital_literacy", "primary_device",
    "scam_vulnerability", "monthly_income_inr", "financial_risk_tolerance",
    "family_size", "existing_health_conditions", "employer_type",
    "current_insurance", "emi_comfort", "product_mental_model", "behavioral_archetype",
}


# ---------------------------------------------------------------------------
# Dating/social hydration prompt (US-default, country-injectable)
# ---------------------------------------------------------------------------

_DATING_HYDRATION_PROMPT_TEMPLATE = """You are an expert behavioral researcher analyzing user profiles for a social dating app simulation.

Profile:
- Occupation: {occupation}
- Location: {district}, {state} ({zone})
- Age: {age}
- Sex: {sex}
- Education: {education_level}
- Hobbies & Interests: {hobbies_and_interests}
- Arts/Social persona: {arts_persona}
- Cultural background: {cultural_background}

{country_context}

Task: Estimate the following dating-app-relevant attributes based on this persona's demographics, interests, and cultural background.

Return ONLY valid JSON (no markdown, no explanation):
{{
    "purchasing_power_tier": "High|Mid|Low",
    "digital_literacy": 0-10,
    "primary_device": "Android|iPhone|Desktop|Feature Phone",
    "scam_vulnerability": "High|Low",
    "dating_app_experience": "heavy_user|occasional|never_used",
    "social_sharing_comfort": 0-10,
    "ai_content_comfort": "comfortable|cautious|uncomfortable",
    "photo_availability": "high|medium|low",
    "consent_sensitivity": "high|medium|low",
    "public_pairing_comfort": "excited|open|uncomfortable|hard_no",
    "non_swipe_mechanic_exposure": "familiar|heard_of|never",
    "product_mental_model": "<2-3 sentences on this persona's prior experience with dating/social apps like Tinder or Instagram, their comfort with AI-generated content of themselves, and what they expect vs what a community-voting matching paradigm will actually offer>",
    "behavioral_archetype": "The Skeptic|The Pragmatist|The Enthusiast|The Confused Novice|The Privacy Guardian"
}}

Guidelines:
- dating_app_experience: Urban 18-25 → heavy_user or occasional; 30+ or rural/conservative → occasional or never_used
- social_sharing_comfort: Active social media (Instagram/TikTok content creators, performers, extroverts) → 7-10; private/introverted/conservative backgrounds → 2-4
- ai_content_comfort: Tech-savvy Gen Z digital natives → comfortable; privacy-conscious users, older → cautious; conservative/religious backgrounds → uncomfortable
- photo_availability: Active Instagram/TikTok with regular photos → high; modest cultural background or no social media → low
- consent_sensitivity: Privacy-conscious, introverted, conservative cultural background, or low social_sharing_comfort → high; open sharers who are comfortable being public → low
- public_pairing_comfort (THE most important field): This measures how comfortable the persona is with being AI-paired with a stranger and shown to a community for voting. Extroverts with high social media presence → excited or open; introverts, privacy-sensitive, conservative backgrounds → uncomfortable or hard_no
- non_swipe_mechanic_exposure: Has used Hinge/Coffee Meets Bagel/Bumble Prompts → familiar; Tinder-only dating history → never; has read about alternative dating mechanics or listened to dating podcasts → heard_of
- product_mental_model: Ground in Tinder/Bumble/Hinge familiarity as the baseline mental model. Note the paradigm shift: "you don't choose who sees you, the community helps choose for you." Anticipate Dater/Matcher role confusion — most users default to Dater because that maps to their existing mental model.
- behavioral_archetype (dating context):
    "The Skeptic" = wary of AI-generated photos being shown to strangers; drops at avatar consent or couple image reveal; needs privacy assurance
    "The Pragmatist" = willing to try if UX is clear and the match quality value is evident; practical, not brand-driven
    "The Enthusiast" = excited by novel social concept; shares willingly; natural early adopter who evangelizes to friends
    "The Confused Novice" = trained on Tinder swipe model; disoriented by community voting; needs heavy education and handholding
    "The Privacy Guardian" = fine with the concept in principle, but drops at ANY photo/AI/consent gate where control feels insufficient; reads permissions carefully
"""

_DATING_COUNTRY_CONTEXT_US = """Country context (United States):
- Dating app usage is extremely high among 18-35; Tinder, Hinge, Bumble all widely known
- Gen Z (18-26) is generally comfortable with AI features and social media sharing
- Privacy concerns are growing post-GDPR/CCPA awareness, especially in liberal urban markets
- College students (18-22) are highly social-media-active; many aspire to Instagram/TikTok presence
- Conservative regions (rural Midwest, South) have lower comfort with novel social mechanics
"""

_DATING_COUNTRY_CONTEXT_IN = """Country context (India):
- Dating app usage growing fast in metros (Bumble, Tinder, TrulyMadly); minimal in Tier 2/3/rural
- Urban Indian youth (18-28) is highly active on Instagram/YouTube; TikTok-equivalent comfort
- Conservative social norms in many regions mean lower public_pairing_comfort for women especially
- Privacy consciousness is rising; AI-generated content awareness is still low
- Very few users have encountered non-swipe mechanics; Dater/Matcher distinction will be novel
"""

_DATING_ENRICHED_KEYS = {
    "purchasing_power_tier", "digital_literacy", "primary_device", "scam_vulnerability",
    "dating_app_experience", "social_sharing_comfort", "ai_content_comfort",
    "photo_availability", "consent_sensitivity", "public_pairing_comfort",
    "non_swipe_mechanic_exposure", "product_mental_model", "behavioral_archetype",
}


# ---------------------------------------------------------------------------
# PersonaHydrator
# ---------------------------------------------------------------------------

class PersonaHydrator:
    """Enriches personas with psychographic data. Domain and country aware."""

    async def hydrate_persona(
        self,
        persona: RawPersona,
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> EnrichedPersona:
        """Enrich a single persona with psychographic data, preserving rich narratives."""
        if product_domain == "dating":
            template = _DATING_HYDRATION_PROMPT_TEMPLATE
            known_keys = _DATING_ENRICHED_KEYS
            country_context = _DATING_COUNTRY_CONTEXT_US if country == "US" else _DATING_COUNTRY_CONTEXT_IN
            prompt = template.format(
                occupation=persona.occupation,
                district=persona.district,
                state=persona.state,
                zone=persona.zone,
                age=persona.age,
                sex=persona.sex,
                education_level=persona.education_level,
                hobbies_and_interests=persona.hobbies_and_interests or persona.hobbies_and_interests_list or "Not provided",
                arts_persona=persona.arts_persona or "Not provided",
                cultural_background=persona.cultural_background or "Not provided",
                country_context=country_context,
            )
        else:  # fintech (default)
            template = _FINTECH_HYDRATION_PROMPT_TEMPLATE
            known_keys = _FINTECH_ENRICHED_KEYS
            country_context = _FINTECH_COUNTRY_CONTEXT_US if country == "US" else _FINTECH_COUNTRY_CONTEXT_IN
            prompt = template.format(
                occupation=persona.occupation,
                district=persona.district,
                state=persona.state,
                zone=persona.zone,
                age=persona.age,
                sex=persona.sex,
                education_level=persona.education_level,
                first_language=persona.first_language,
                professional_persona=persona.professional_persona or "Not provided",
                cultural_background=persona.cultural_background or "Not provided",
                country_context=country_context,
            )

        try:
            response = await gemini_client.generate_flash(prompt)
            enriched_data = gemini_client.parse_json_response(response)
            enriched_data = {k: v for k, v in enriched_data.items() if k in known_keys}

            return EnrichedPersona(
                uuid=persona.uuid,
                occupation=persona.occupation,
                state=persona.state,
                district=persona.district,
                zone=persona.zone,
                age=persona.age,
                sex=persona.sex,
                education_level=persona.education_level,
                first_language=persona.first_language,
                # Preserve rich narrative fields
                professional_persona=persona.professional_persona,
                cultural_background=persona.cultural_background,
                linguistic_persona=persona.linguistic_persona,
                hobbies_and_interests=persona.hobbies_and_interests,
                skills_and_expertise=persona.skills_and_expertise,
                career_goals_and_ambitions=persona.career_goals_and_ambitions,
                sports_persona=persona.sports_persona,
                arts_persona=persona.arts_persona,
                travel_persona=persona.travel_persona,
                culinary_persona=persona.culinary_persona,
                **enriched_data,
            )
        except Exception:
            return self._fallback_enrichment(persona, product_domain=product_domain)

    def _fallback_enrichment(self, persona: RawPersona, product_domain: str = "fintech") -> EnrichedPersona:
        """Rule-based fallback if LLM fails."""
        is_urban = persona.zone == "Urban"
        is_young = persona.age < 35
        has_education = persona.education_level not in ["Illiterate", "Primary"]

        digital_literacy = 7 if (is_urban and is_young and has_education) else 3

        base = dict(
            uuid=persona.uuid,
            occupation=persona.occupation,
            state=persona.state,
            district=persona.district,
            zone=persona.zone,
            age=persona.age,
            sex=persona.sex,
            education_level=persona.education_level,
            first_language=persona.first_language,
            professional_persona=persona.professional_persona,
            cultural_background=persona.cultural_background,
            linguistic_persona=persona.linguistic_persona,
            hobbies_and_interests=persona.hobbies_and_interests,
            skills_and_expertise=persona.skills_and_expertise,
            career_goals_and_ambitions=persona.career_goals_and_ambitions,
            sports_persona=persona.sports_persona,
            arts_persona=persona.arts_persona,
            travel_persona=persona.travel_persona,
            culinary_persona=persona.culinary_persona,
            purchasing_power_tier="Mid" if is_urban else "Low",
            digital_literacy=digital_literacy,
            primary_device="Android" if is_young else "Feature Phone",
            scam_vulnerability="Low" if has_education else "High",
        )

        if product_domain == "dating":
            base.update(
                dating_app_experience="occasional",
                social_sharing_comfort=5,
                ai_content_comfort="cautious",
                photo_availability="medium",
                consent_sensitivity="medium",
                public_pairing_comfort="open",
                non_swipe_mechanic_exposure="never",
            )
        else:  # fintech
            base.update(
                monthly_income_inr=25000 if is_urban else 12000,
                financial_risk_tolerance="High" if is_young else "Low",
                family_size=3,
                existing_health_conditions=persona.age >= 45,
                employer_type="self_employed",
                current_insurance=False,
                emi_comfort="comfortable" if is_urban and is_young else "uncomfortable",
            )

        return EnrichedPersona(**base)

    async def hydrate_batch(
        self,
        personas: list[RawPersona],
        product_domain: str = "fintech",
        country: str = "IN",
    ) -> list[EnrichedPersona]:
        """Hydrate multiple personas concurrently."""
        tasks = [self.hydrate_persona(p, product_domain=product_domain, country=country) for p in personas]
        return await tqdm.gather(*tasks, desc="Hydrating personas")


# Global singleton
persona_hydrator = PersonaHydrator()
