class QueryExpander:

    def __init__(self):

        self.synonyms = {

            "credit hours": [

                "number of credit hours",

                "total credits",

                "عدد الساعات المعتمدة"

            ],

            "study plan": [

                "academic plan",

                "degree plan",

                "الخطة الدراسية"

            ],

            "graduation": [

                "degree requirements",

                "graduation requirements",

                "متطلبات التخرج"

            ],

            "course": [

                "subject",

                "academic course",

                "مقرر",

                "مادة"

            ],

            "semester": [

                "academic term",

                "الفصل الدراسي",

                "الترم"

            ],

            "final exams": [

                "final examinations",

                "end of semester exams",

                "الاختبارات النهائية"

            ],

            "admission": [

                "university admission",

                "acceptance requirements",

                "القبول الجامعي"

            ]

        }

    def expand(self, question: str) -> list[str]:

        expanded_queries = [question]

        normalized_question = question.lower()

        for keyword, alternatives in self.synonyms.items():

            if keyword in normalized_question:

                for alternative in alternatives:

                    expanded_queries.append(

                        question + " " + alternative

                    )

        return list(dict.fromkeys(expanded_queries))