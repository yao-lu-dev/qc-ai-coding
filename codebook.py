"""Canonical code tables, MAXQDA crosswalks and the prompt rendering of the codebook.

Source of truth for code ids / crosswalk: Project docs
  claude/规范码表 child(供核对).md, claude/规范码表 parent(供核对).md (2026-09-09).
Definitions: Shaobing Su's codebooks (child 2023-06-01, parent 2023-06-06), verbatim unless `src` says otherwise.

src values
  codebook  - verbatim from the codebook docx
  fixed     - codebook text with an obvious copy-paste error corrected (listed in FIXES)
  adapted   - parent side: the parent docx copied the child-perspective definition; rewritten
              from the parent's perspective (listed in FIXES)
  practice  - code used in MAXQDA but absent from the docx; definition drafted by us
All non-`codebook` definitions are PILOT v0 and must be confirmed in the codebook finalisation
step before prompts are frozen.
"""
import os
import re

CODEBOOK_VERSION = "v1-approved-2026-11-02"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


# --------------------------------------------------------------------------------------
# CHILD (76 canonical codes)
# --------------------------------------------------------------------------------------
_C1 = "1. Current school experiences"
_C2 = "2. Past school experiences (elementary school in the US)"
_C3 = "3. Peer connection"
_C4 = "4. Separation experiences"
_C5 = "5. Reunification experiences"
_C6 = "6. Current family experience"
_C7 = "7. Chinese immigrant community"
_C8 = "8. Neighborhood experience"
_C9 = "9. Child mental health"
_C10 = "10. Future orientation"
_C11 = "11. FSI program (planned family intervention)"
_C12 = "12. Self evaluation"
_C13 = "13. Other evaluation"
_C14 = "14. Parent evaluation"

CHILD_CODES = [
    # id, category, name, definition, src
    ("1.1", _C1, "Positive experience", "Positive experiences in general and at specific contexts (classroom, after school program) with specific people (e.g., teachers, peers, coaches) at current school", "codebook"),
    ("1.2", _C1, "Negative/challenging experience", "Negative/challenging/unsatisfied experiences (e.g., stress, pressure, discrimination, racism etc.) in general and at specific contexts (classroom, afterschool program) with specific people (e.g., teachers, peers, coaches) at current school", "codebook"),
    ("1.3", _C1, "Teacher/coach interaction/support", "Interaction with teachers, perception of teachers, and teacher support at current school", "codebook"),
    ("1.4", _C1, "Peers/classmates interaction/support", "Interaction with peers/classmates, perception of peers/classmates, and support received from peers at current school", "codebook"),
    ("1.5", _C1, "Other support", "Support received from other individuals (e.g., parents, relatives, or other people) on current school work", "codebook"),
    ("1.6", _C1, "Programs, activities, and workload", "Workload, activities, programs at current school", "codebook"),
    ("1.7", _C1, "Coping/problem solving", "Using strategies or techniques to address challenges/risks experienced at current school", "codebook"),
    ("1.8", _C1, "Expected changes/improvement", "Changes/improvement expected to see at current school", "codebook"),
    ("1.9", _C1, "Actions/strategies for improvement", "Actions and strategies that may bring in changes and improvement to the school", "codebook"),
    ("2.1", _C2, "Positive experience", "Positive experiences in general and at specific contexts (classroom, afterschool program) with specific people (e.g., teachers, peers, coaches) at elementary school", "codebook"),
    ("2.2", _C2, "Negative/challenging experience", "Negative/challenging/unsatisfied experiences (e.g., stress, pressure, discrimination, racism etc.) in general and at specific contexts (classroom, afterschool program) with specific people (e.g., teachers, peers, coaches) at elementary school", "codebook"),
    ("2.3", _C2, "Teacher/coach interaction/support", "Interaction with teachers, perception of teachers, and teacher support at elementary school", "codebook"),
    ("2.4", _C2, "Peers/classmates interaction/support", "Interaction with peers/classmates, perception of peers/classmates, and support received from peers at elementary school", "codebook"),
    ("2.5a", _C2, "Other support", "Support received from other individuals (e.g., parents, relatives, or other people) on school work at elementary school", "codebook"),
    ("2.5b", _C2, "Programs, activities, and workload", "Workload, activities, programs at elementary school", "codebook"),
    ("2.6", _C2, "Coping/problem solving", "Using strategies or techniques to address challenges/risks experienced at elementary school", "codebook"),
    ("3.1", _C3, "Number of peers/friends", "Number of friends", "codebook"),
    ("3.2", _C3, "Peer relationship", "Descriptions about friends and friendship", "codebook"),
    ("4.1", _C4, "Awareness/knew", "Being aware of parent-child separation", "codebook"),
    ("4.2", _C4, "Reasons for separation", "Understanding reasons for separation", "codebook"),
    ("4.3", _C4, "Substitute caregivers", "Demographics about the substitute caregivers", "codebook"),
    ("4.4", _C4, "Interaction with other kids", "Interaction with other kids (e.g., cousins, siblings) during separation", "codebook"),
    ("4.5", _C4, "Positive experiences", "Positive experiences during separation, including good living experiences in the extended family, positive relationship with family members in the household, and other positive experiences.", "codebook"),
    ("4.6", _C4, "Negative experiences", "Negative experiences during separation, including bad living experiences in the extended family, challenging relationship with family members in the household, and other negative experiences.", "codebook"),
    ("4.7", _C4, "Parent-child interaction", "Interaction with biological parents during separation, including frequency of contact, means of contact, and length of visits etc.", "codebook"),
    ("4.10", _C4, "Unstable care", "Switching caregivers frequently during separation (e.g., moving between grandparents of both parental sides, changing nannies)", "codebook"),
    ("4.11", _C4, "Schools", "School experiences in China", "codebook"),
    ("4.12", _C4, "Perspectives about separation", "Child's perception of separation, including the influence of separation and positive aspects of separation", "codebook"),
    ("4.13", _C4, "Advice for separated children", "Advice for separated-reunited children who just returned to the US", "codebook"),
    ("4.14", _C4, "Advice for separated parents", "Advice for separated-reunited parents", "codebook"),
    ("4.15", _C4, "Age / duration of separation", "Child's age at separation and/or length of separation", "practice"),
    ("5.1", _C5, "Family reunification", "Family reunification experiences in the family and with other family members in general", "codebook"),
    ("5.2", _C5, "Other reunification challenges", "Other challenges upon reunification such as language, interpersonal relationship, and adaptation other than challenges in the family", "codebook"),
    ("5.3", _C5, "Positive experiences at reunification", "Positive experiences upon returning to the US / reuniting with parents", "practice"),
    ("5.4", _C5, "Negative experiences at reunification", "Negative / difficult experiences upon returning to the US / reuniting with parents", "practice"),
    ("5.5", _C5, "Coping at reunification", "Strategies used to cope with reunification challenges", "practice"),
    ("6.1", _C6, "General family experience", "General experiences in the family", "codebook"),
    ("6.2", _C6, "Parenting", "Biological parents' parenting style", "codebook"),
    ("6.3", _C6, "Parents availability/engagement", "Parents' daily schedules, workload, and availability to the child and engagement in parenting", "codebook"),
    ("6.4", _C6, "Relationship with mother", "Interaction and relationship with mother, including positive and negative experiences", "codebook"),
    ("6.5", _C6, "Closeness with mother", "Moments when the child feels close to mom.", "codebook"),
    ("6.6", _C6, "Less warmth/conflicts with mother", "Moments when the child has a difficult relationship with mom.", "codebook"),
    ("6.7", _C6, "Relationship with father", "Interaction and relationship with father, including positive and negative experiences", "codebook"),
    ("6.8", _C6, "Closeness with father", "Moments when the child feels close to dad.", "fixed"),
    ("6.9", _C6, "Less warmth/conflicts with father", "Moments when the child has difficult relationship with dad.", "codebook"),
    ("6.10", _C6, "Parental marital relationship", "Perceived relationships between parents", "codebook"),
    ("6.11", _C6, "Relationship with siblings", "Interaction and relationship with siblings, including positive and negative experiences", "codebook"),
    ("6.12", _C6, "Siblings' relationship with parents", "Relationship between siblings and parents", "codebook"),
    ("6.13", _C6, "Challenges in family", "Challenges/difficulties/stress facing by the family", "codebook"),
    ("6.14", _C6, "Coping strategies", "Strategies or techniques used to address challenges/risks experienced in the family", "fixed"),
    ("6.15", _C6, "Support/resources", "Resources/support/protective factors for overcoming challenges", "codebook"),
    ("6.16", _C6, "Expected changes/improvement", "Changes/improvement expected to see in the family", "codebook"),
    ("6.17", _C6, "Interaction focus", "What parent-child interactions mainly revolve around", "practice"),
    ("6.18", _C6, "Educational expectations", "Parents' educational expectations for the child", "practice"),
    ("7.1", _C7, "General perspectives", "General perspective about the Chinese immigrant community", "codebook"),
    ("7.2", _C7, "Community engagement", "Engaging in community activities, including cultural events and community services.", "codebook"),
    ("7.3", _C7, "Feelings about engagement", "Feelings about being part in community activities and interactions with community members.", "codebook"),
    ("7.4", _C7, "Expected changes/improvement", "Changes/improvement expected to see in the Chinese immigrant community", "codebook"),
    ("8", _C8, "Neighborhood experience", "Experiences in the neighborhood, including engaging in community activities and interactions with neighbors.", "codebook"),
    ("9.1", _C9, "Mental health status", "Self-perceived mental health status", "codebook"),
    ("9.2", _C9, "Relaxed experiences", "Happy and relaxed experiences", "codebook"),
    ("9.3", _C9, "Stressed experiences", "Stressed or upset experiences", "codebook"),
    ("9.4", _C9, "Coping strategies", "Strategies or methods used to cope with mental stress", "codebook"),
    ("9.5", _C9, "Family support", "Resources/support from the family for the child to overcome mental stress", "codebook"),
    ("9.6", _C9, "Other support", "Resources/support from the contexts or individuals for the child to overcome mental stress", "codebook"),
    ("9.7", _C9, "Helpfulness of support", "Perception about helpfulness of support received", "codebook"),
    ("9.8", _C9, "Sleep", "Average time of daily sleep and quality of sleep", "codebook"),
    ("9.9", _C9, "Support needed for mental health", "Support or resources needed to improve mental health", "codebook"),
    ("10.1", _C10, "Future goals", "Goals to pursue in the future", "codebook"),
    ("10.2", _C10, "Confidence in achieving goals", "Child's confidence in achieving the goals in the future", "codebook"),
    ("10.3", _C10, "Needed support", "Support needed to pursue goals", "codebook"),
    ("11.1", _C11, "Advices for FSI", "Providing advices for knowledge, skills, and activities to involve in the FSI", "codebook"),
    ("11.2", _C11, "Attracting families", "Advice on how to make the program attractive to Chinese immigrant families", "codebook"),
    ("12", _C12, "Self evaluation", "Children's description of themselves", "codebook"),
    ("13", _C13, "Other evaluation", "Friends' description about the child participant", "codebook"),
    ("14", _C14, "Parent evaluation", "Parents' description of the child participant, as reported by the child (e.g., \"how would your parents describe you?\")", "practice"),
]

CHILD_XWALK = {
    "self evaluation": "12",
    "current school > programs": "1.6",
    "child mental health > coping": "9.4",
    "peer connection > peer relationship": "3.2",
    "separation experience > sub caregivers": "4.3",
    "child mental health > status": "9.1",
    "immigrant community > engage": "7.2",
    "fsi program > advice_program": "11.1",
    "child mental health > sleep": "9.8",
    "child mental health > positive": "9.2",
    "immigrant community > gen exp": "7.1",
    "current family > child_sibling": "6.11",
    "current family > relation_dad": "6.7",
    "current family > close_mom": "6.5",
    "child mental health > other_support": "9.6",
    "future goals > goals": "10.1",
    "past school > programs": "2.5b",
    "separation experience > aware": "4.1",
    "separation experience > perception": "4.12",
    "other evaluation": "13",
    "child mental health > negative": "9.3",
    "past school > positive exp": "2.1",
    "current family > relation_mom": "6.4",
    "peer connection > # peers": "3.1",
    "current family > conflict_mom": "6.6",
    "future goals > confidence": "10.2",
    "separation experience > parent-child contact": "4.7",
    "child mental health > fam_support": "9.5",
    "separation experience > age_separation": "4.15",
    "neighbor": "8",
    "immigrant community > expected improve": "7.4",
    "separation experience > schools": "4.11",
    "separation experience > advice_parent": "4.14",
    "current family > parent_marriage": "6.10",
    "reunification experience > gen exp": "5.1",
    "fsi program > recruit": "11.2",
    "current school > negative experience": "1.2",
    "past school > teacher": "2.3",
    "current family > challenges": "6.13",
    "future goals > support": "10.3",
    "current school > teacher": "1.3",
    "current school > other support": "1.5",
    "separation experience > positive exp": "4.5",
    "separation experience > advice_child": "4.13",
    "current family > conflict_dad": "6.9",
    "current school > positive experience": "1.1",
    "current school > expected improve": "1.8",
    "past school > negative exp": "2.2",
    "child mental health > support needed": "9.9",
    "current family > coping": "6.14",
    "current family > expected improve": "6.16",
    "reunification experience > positive_exp": "5.3",
    "current family > parent_sibling": "6.12",
    "current school > peer": "1.4",
    "current school > self coping": "1.7",
    "current family > close_dad": "6.8",
    "current school > coping": "1.7",
    "current family > gen exp": "6.1",
    "child mental health > positive > negative": "9.3",
    "child mental health > helpfulness_sup": "9.7",
    "past school > peer": "2.4",
    "current family > support": "6.15",
    "current family > interaction focus": "6.17",
    "current family > edu expectation": "6.18",
    "past school > coping": "2.6",
    "immigrant community > engage > feel": "7.3",
    "parent evaluation": "14",
    "past school > other support": "2.5a",
    "current school > expected improve > actions_change": "1.9",
    "current family > conflict_mom > close_dad": "6.8",
    "reunification experience > negative_exp": "5.4",
    "current school > negative experience > positive experience": "1.1",
    "separation experience > negative exp": "4.6",
    "red": "DROP",
    "programs": "2.5b",
    "reunification experience > coping": "5.5",
    "reunification experience > challenges": "5.2",
    "separation experience > unstable care": "4.10",
    "current family > parenting": "6.2",
    "current school > actions_change": "1.9",
    "immigrant community > feel": "7.3",
    "separation experience": "4.15",
    "separation experience > reasons": "4.2",
    "separation experience > interact_other kids": "4.4",
}

# --------------------------------------------------------------------------------------
# PARENT (89 operative codes = codes actually used in the consensus coding)
# --------------------------------------------------------------------------------------
_PW = "W. Parent's work/employment"
_PCF = "CF. Current family"
_PS = "S. Separation (child raised in China)"
_PR = "R. Reunification (child brought back to the US)"
_PPMH = "PMH. Parent mental health"
_POTH = "O. Other parent-level topics"
_P1 = "1. Child's current school experiences"
_P2 = "2. Child's past school experiences (first school in the US)"
_P3 = "3. Child's peer connection"
_P4 = "4. Separation experiences (child-level / advice)"
_P6 = "6. Family experience (general)"
_P7 = "7. Chinese immigrant community"
_P9 = "9. Child mental health"
_P11 = "11. FSI program (planned family intervention)"
_P12 = "12-13. Evaluation of the parent"

PARENT_CODES = [
    ("W1.1", _PW, "Jobs", "Work that the parent does for living.", "codebook"),
    ("W1.2", _PW, "Feelings about the work", "The parent's feelings about the work, including positive and/or negative feelings.", "codebook"),
    ("W1.3", _PW, "Challenges", "Challenges or difficulties the parent experienced at work", "codebook"),
    ("W1.4", _PW, "Support for challenges", "Support that the parent received to handle challenges", "codebook"),
    ("W1.5", _PW, "Expected changes", "Changes that the parent expected to see in their work/business", "codebook"),
    ("CF2.1", _PCF, "Mother engagement", "Mother's engagement in the family, including spending time with the family and kids' activities.", "codebook"),
    ("CF2.2", _PCF, "Mother-child relationship", "Mother's relationship with the indexed child", "codebook"),
    ("CF2.3", _PCF, "Mother-child conflicts", "Difficulties in the relationship between mother and the child", "codebook"),
    ("CF2.4", _PCF, "Coping with mother-child conflicts", "Coping with conflicts between mother and the indexed child", "codebook"),
    ("CF2.4b", _PCF, "Coping with father-child conflicts", "Coping with conflicts between father and the indexed child", "practice"),
    ("CF2.5a", _PCF, "Father-child relationship", "Father's relationship with the indexed child", "codebook"),
    ("CF2.5b", _PCF, "Father engagement", "Father's engagement in parenting and child's school activities", "codebook"),
    ("CF2.5c", _PCF, "Father-child conflicts", "Difficulties in the relationship between father and the child", "practice"),
    ("CF2.6", _PCF, "Parents' efforts on improving family functioning", "Parents make efforts on improving family functioning (e.g., scheduling family time, spending more time with the child)", "codebook"),
    ("CF2.7", _PCF, "Effectiveness of efforts", "Effectiveness of efforts that parents made to improve family functioning", "codebook"),
    ("CF2.8", _PCF, "Perception of family relationship", "Parent's perception of current family relationship", "codebook"),
    ("CF2.9", _PCF, "Expected changes in family", "Changes (e.g., improved financial situation and relationship) that the parent expects to see in the family", "fixed"),
    ("CF2.10", _PCF, "Interaction focus", "What parent-child interactions mainly revolve around", "practice"),
    ("CF2.11", _PCF, "Educational expectations", "Parents' educational expectations for the child", "practice"),
    ("CF2.12", _PCF, "Support needed", "Support or resources the family needs but does not have", "practice"),
    ("S3.1", _PS, "Number of satellite babies", "The number of satellite babies in the family", "codebook"),
    ("S3.2", _PS, "Reasons for separation", "Reasons for parents to send the baby back to China for rearing", "codebook"),
    ("S3.3", _PS, "Accompanies", "Other US accompanies (e.g., siblings) with the child during separation", "codebook"),
    ("S3.4", _PS, "Age at separation", "Child's age at separation", "codebook"),
    ("S3.5", _PS, "Parental feelings", "Parents' feelings (e.g., regret, upset, depressed, resigned) about sending the child back to China.", "codebook"),
    ("S3.6", _PS, "Child's early life", "Child's life in China", "codebook"),
    ("S3.7a", _PS, "Child's relationship with substitute caregivers", "Child's relationship with substitute caregivers in China", "codebook"),
    ("S3.7b", _PS, "Substitute caregivers", "Demographics about the substitute caregivers", "codebook"),
    ("S3.8", _PS, "Living environment", "Child's living environment in China", "codebook"),
    ("S3.9", _PS, "Child's feelings", "Child's feelings about separating from parents.", "codebook"),
    ("S3.10", _PS, "School in China", "Child's school experiences in China", "codebook"),
    ("S3.11", _PS, "Contact", "Means by which the parents used to contact the child", "codebook"),
    ("S3.12", _PS, "Parent-child interaction", "Parents' interaction with the child during separation", "codebook"),
    ("S3.14", _PS, "Perceived impact of separation", "Parents' perception of the impact of separation", "codebook"),
    ("S3.15", _PS, "Adult who accompanied the child to China", "Who took / accompanied the child to China and how", "practice"),
    ("S3.16", _PS, "Resources / support during separation", "Advice, help or resources parents received during separation", "practice"),
    ("R4.1", _PR, "Age at reunification", "Child's age at reunification", "codebook"),
    ("R4.2", _PR, "Reasons for reunification", "Reasons for parents to bring the baby back to the US", "codebook"),
    ("R4.3", _PR, "Child's return", "Who brought the child back to the US and how", "codebook"),
    ("R4.4", _PR, "Substitute caregivers as accompanies", "Substitute caregivers came to the US with the child at reunification", "codebook"),
    ("R4.6", _PR, "Parents spending time with the child", "Parents spent some time with the child in China before bringing the child back to the US", "codebook"),
    ("R4.7", _PR, "Parental engagement following reunification", "Parents' engagement in family and parenting following reunification", "codebook"),
    ("R4.8", _PR, "Parents' feelings about family engagement", "Parents' feelings about their engagement in parenting at the beginning of reunification", "codebook"),
    ("R4.9", _PR, "Child's reactions at reunification", "Child's reactions (i.e., social emotional and behavioral performance) at the beginning of reunification", "codebook"),
    ("R4.10", _PR, "US substitute caregivers", "Substitute caregivers in the US at the beginning of reunification", "codebook"),
    ("R4.11", _PR, "Child's challenges", "Challenges with the child following reunification", "codebook"),
    ("R4.12", _PR, "Child's language learning", "Child's language learning (English, Chinese) following reunification", "codebook"),
    ("R4.13", _PR, "Social support", "Support received for child care during reunification", "codebook"),
    ("R4.14", _PR, "Challenges in the reunification process", "Logistical / legal challenges in bringing the child back", "practice"),
    ("PMH.1", _PPMH, "Mental health status", "Parent's self-perceived mental health status", "practice"),
    ("PMH.2", _PPMH, "Relaxed / positive experiences", "Parent's happy or relaxed experiences", "practice"),
    ("PMH.3", _PPMH, "Stressed / negative experiences", "Parent's stressed or upset experiences", "practice"),
    ("PMH.4", _PPMH, "Sleep", "Parent's sleep duration and quality", "practice"),
    ("SMH", _POTH, "Spouse mental health", "Parent's perception of the spouse's mental health", "practice"),
    ("CP", _POTH, "Child personality", "Parent's description of the child's personality / temperament", "practice"),
    ("RL", _POTH, "Recent life", "How the parent has been doing recently (interview opener)", "practice"),
    ("CU", _POTH, "Culture / heritage transmission", "Chinese culture, language and values and their transmission to the child", "practice"),
    ("1.G", _P1, "General experience", "General description of the child's current school experience", "practice"),
    ("1.1", _P1, "Positive experience", "Child's positive experiences in general and at specific contexts (classroom, after school program) with specific people (e.g., teachers, peers, coaches) at current school", "codebook"),
    ("1.2", _P1, "Negative/challenging experience", "Child's negative/challenging/unsatisfied experiences (e.g., stress, pressure, discrimination, racism etc.) in general and at specific contexts (classroom, afterschool program) with specific people (e.g., teachers, peers, coaches) at current school", "codebook"),
    ("1.5", _P1, "Other support", "Support the child received from other individuals (e.g., parents, relatives, or other people) on current school work", "codebook"),
    ("1.6", _P1, "Programs, activities, and workload", "Child's workload, activities, programs at current school (including after-school programs)", "fixed"),
    ("1.8", _P1, "Expected changes/improvement", "Changes/improvement the parent expected to see at current school", "codebook"),
    ("2.G", _P2, "General experience", "General description of the child's first school experience in the US", "practice"),
    ("2.1", _P2, "Positive experience", "Positive experiences in general and at specific contexts (classroom, afterschool program) with specific people (e.g., teachers, peers, coaches) in the first school (preschool/elementary school) in the US", "codebook"),
    ("2.2", _P2, "Negative/challenging experience", "Negative/challenging/unsatisfied experiences (e.g., stress, pressure, discrimination, racism etc.) in general and at specific contexts (classroom, afterschool program) with specific people (e.g., teachers, peers, coaches) in the first school (preschool/elementary school) in the US", "codebook"),
    ("2.3", _P2, "Teacher/coach interaction/support", "Interaction with teachers, perception of teachers, and teacher support in the first school (preschool/elementary school) in the US", "codebook"),
    ("2.5a", _P2, "Other support", "Support received from other individuals (e.g., parents, relatives, or other people) on school work in the first school (preschool/elementary school) in the US", "codebook"),
    ("3", _P3, "Child peer connection", "Child's friends and peer relationships as described by the parent", "practice"),
    ("4.10", _P4, "Unstable care", "Switching caregivers frequently during separation (e.g., moving between grandparents of both parental sides, changing nannies)", "codebook"),
    ("4.12", _P4, "Perspectives about separation", "The child's perception of the separation (as reported by the parent), including its influence and positive aspects", "adapted"),
    ("4.13", _P4, "Advice for separated children", "Advice for separated-reunited children", "codebook"),
    ("4.14", _P4, "Advice for separated parents", "Advice for separated-reunited parents", "codebook"),
    ("6.2", _P6, "Parenting", "Biological parents' parenting style", "codebook"),
    ("6.13", _P6, "Challenges in family", "Challenges/difficulties/stress facing by the family", "codebook"),
    ("6.15", _P6, "Support", "Resources/support/protective factors for overcoming challenges", "codebook"),
    ("7.1", _P7, "General perspectives", "General perspective about the Chinese immigrant community", "codebook"),
    ("7.2", _P7, "Community engagement", "Engaging in community activities, including cultural events and community services.", "codebook"),
    ("7.3", _P7, "Feelings about engagement", "Feelings about being part in community activities and interactions with community members.", "codebook"),
    ("7.4", _P7, "Expected changes/improvement", "Changes/improvement expected to see in the Chinese immigrant community", "codebook"),
    ("9.1", _P9, "Mental health status", "The child's mental health status as perceived by the parent", "adapted"),
    ("9.5", _P9, "Family support", "Resources/support from the family for the child to overcome mental stress", "codebook"),
    ("9.6", _P9, "Other support", "Resources/support from the contexts or individuals for the child to overcome mental stress", "codebook"),
    ("9.9", _P9, "Support needed for mental health", "Support or resources needed to improve the child's mental health", "adapted"),
    ("9.10", _P9, "Influencing factors", "Factors the parent believes influence the child's mental health", "practice"),
    ("11.1", _P11, "Advices for FSI", "Providing advices for knowledge, skills, and activities to involve in the FSI", "codebook"),
    ("11.2", _P11, "Attracting families", "Advice on how to make the program attractive to Chinese immigrant families", "codebook"),
    ("12", _P12, "Self evaluation", "The parent's description or evaluation of themselves (e.g., as a parent)", "adapted"),
    ("13", _P12, "Other evaluation", "How the child describes or evaluates the parent, as reported by the parent", "adapted"),
]

PARENT_XWALK = {
    "reunification > ch_reaction": "R4.9",
    "separation > subcaregiver": "S3.7b",
    "current family > gen_fam_relation": "CF2.8",
    "reunification > ch_challenge": "R4.11",
    "immigrant community > engage": "7.2",
    "parent mental health > status": "PMH.1",
    "past school > gen_exp": "2.G",
    "self evaluation": "12",
    "separation > p_perception": "S3.14",
    "fsi program > advce_program": "11.1",
    "parent mental health > negative": "PMH.3",
    "child mental health > status": "9.1",
    "current family > engage_mom": "CF2.1",
    "reunification > social_support": "R4.13",
    "separation > parent-child-interaction": "S3.12",
    "ch_personality": "CP",
    "current school > gen_exp": "1.G",
    "immigrant community > engage_feel": "7.3",
    "child mental health > resources": "9.6",
    "child mental health > support needed": "9.9",
    "separation > reason": "S3.2",
    "current family > conflict_mom": "CF2.3",
    "current family > work/employment > job": "W1.1",
    "immigrant community > gen exp": "7.1",
    "parent mental health > sleep": "PMH.4",
    "reunification > parent_engage": "R4.7",
    "separation > ch_subcaregiver_relation": "S3.7a",
    "current family > close_mom": "CF2.2",
    "parent mental health > positive": "PMH.2",
    "separation > parent-child contact": "S3.11",
    "spouse_mh": "SMH",
    "current family > gen_parenting": "6.2",
    "recent life": "RL",
    "current family > edu_expectation": "CF2.11",
    "current family > engage_dad": "CF2.5b",
    "current family > expected improve": "CF2.9",
    "reunification > advice_parent": "4.14",
    "child mental health > influencing factors": "9.10",
    "immigrant community > expected_improve": "7.4",
    "past school > neg_exp": "2.2",
    "reunification > advice_ch": "4.13",
    "reunification > age": "R4.1",
    "fsi program > recruit": "11.2",
    "reunification > ch_language": "R4.12",
    "separation > ch_reaction": "S3.9",
    "ch_evaluate_parent": "13",
    "separation > age at separation": "S3.4",
    "current family > work/employment > feel": "W1.2",
    "current school > exp_improve": "1.8",
    "reunification > how_ch_return": "R4.3",
    "separation > adult_accomp": "S3.15",
    "separation > school": "S3.10",
    "separation > living_condition": "S3.8",
    "separation > satellite babies #": "S3.1",
    "current family > close_dad": "CF2.5a",
    "past school > teacher": "2.3",
    "ch peer connection": "3",
    "current school > neg_exp": "1.2",
    "past school > positive exp": "2.1",
    "reunification > us_subcaregiver": "R4.10",
    "child mental health > parent_efforts": "9.5",
    "current family > work/employment > challenge": "W1.3",
    "separation > parent_feel": "S3.5",
    "current family > conflict_dad": "CF2.5c",
    "current family > support_needed": "CF2.12",
    "current family > work/employment > expected improve": "W1.5",
    "past school > parent_support": "2.5a",
    "current family > challenge": "6.13",
    "current family > coping_conflict_mom": "CF2.4",
    "current family > work/employment > support": "W1.4",
    "separation > ch_early_life": "S3.6",
    "current school > pos_exp": "1.1",
    "work/employment > feel": "W1.2",
    "culture": "CU",
    "current family > interaction_focus": "CF2.10",
    "current school > parent_support": "1.5",
    "separation > resources": "S3.16",
    "work/employment > challenge": "W1.3",
    "work/employment > job": "W1.1",
    "current family > improve efforts": "CF2.6",
    "reunification > subcare_accop": "R4.4",
    "separation > other_accomp": "S3.3",
    "work/employment > expected improve": "W1.5",
    "current family > effect_efforts": "CF2.7",
    "reunification > parent_feel_engage": "R4.8",
    "reunification > reasons": "R4.2",
    "afterschool": "1.6",
    "current family > support": "6.15",
    "reunification > p_time_with_child": "R4.6",
    "separation > ch_perception": "4.12",
    "work/employment > support": "W1.4",
    "separation > unstable_care": "4.10",
    "current family > coping_conflict_dad": "CF2.4b",
    "fsi program": "11.1",
    "reunification > challenge to reunite": "R4.14",
}

# Every deviation from the docx text, for the codebook-finalisation hand-off.
FIXES = {
    "child": {
        "6.8": "docx definition says 'close to mom' (copy of 6.5); changed to 'dad'",
        "6.14": "docx definition says 'at elementary school' (copy of 2.6); changed to 'in the family'",
        "6.1": "trailing comma removed",
    },
    "parent": {
        "CF2.9": "docx 'expects to see if the family' -> 'in the family'",
        "1.6": "MAXQDA code 'Afterschool' merged here; '(including after-school programs)' added",
        "4.12": "parent docx definition empty; child definition rewritten from the parent's perspective",
        "9.1": "child-perspective 'Self-perceived mental health status' rewritten: parent's view of the child",
        "9.9": "'improve mental health' -> 'improve the child's mental health'",
        "12": "child-perspective 'Children's description of themselves'; in parent interviews the code holds the parent's self-description",
        "13": "child-perspective 'Friends' description...'; in parent interviews the MAXQDA code is CH_evaluate_parent",
    },
}

# v0 (pilot, 2026-10-18): the hand-typed tables above. Kept for reproducing the v0 runs (runs_v0/).
CODES_V0 = {"child": CHILD_CODES, "parent": PARENT_CODES}


def _load_v1():
    """Codebook V1 as approved by Shaobing Su (2026-11-02): definitions verbatim from the V1 docx
    (tools/extract_codebook_v1.py -> codebook_v1.json). Emerging codes are marked src='v1-added'."""
    import json, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codebook_v1.json")
    v = json.load(open(p))
    return {side: [(c["id"], c["category"], c["name"], c["definition"], "v1-added" if c["added_in_v1"] else "codebook")
                   for c in v[side]] for side in ("child", "parent")}


CODES = CODES_V0 if os.environ.get("QC_CODEBOOK") == "v0" else _load_v1()
if os.environ.get("QC_CODEBOOK") == "v0":
    CODEBOOK_VERSION = "v0-pilot-2026-10-18"
XWALK = {"child": CHILD_XWALK, "parent": PARENT_XWALK}


def code_ids(side):
    return [c[0] for c in CODES[side]]


def code_table(side):
    return {c[0]: dict(id=c[0], category=c[1], name=c[2], definition=c[3], src=c[4]) for c in CODES[side]}


def map_code(side, maxqda_code):
    k = norm(maxqda_code)
    if k not in XWALK[side]:
        raise KeyError(f"unmapped {side} code: {maxqda_code!r}")
    return XWALK[side][k]


def _selfcheck():
    for side, n in (("child", 76), ("parent", 89)):
        assert set(code_ids(side)) == {c[0] for c in CODES_V0[side]}, side
        ids = code_ids(side)
        assert len(ids) == n == len(set(ids)), (side, len(ids), len(set(ids)))
        targets = set(XWALK[side].values()) - {"DROP"}
        missing = targets - set(ids)
        assert not missing, (side, missing)
    assert len(CHILD_XWALK) == 84, len(CHILD_XWALK)
    assert len(PARENT_XWALK) == 95, len(PARENT_XWALK)


_selfcheck()
