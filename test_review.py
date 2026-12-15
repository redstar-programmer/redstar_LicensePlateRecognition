import unittest
from unittest.mock import patch
import korean

class TestReview(unittest.TestCase):
    def test_conflict(self):
        def row(c):
            return {'file':'frame','glyphs':[dict(char=c,box=[240,23,60,110],score=.8)]}
        self.assertEqual(korean.positions([row('가')],'123?4567')[1],'123?4567')
        self.assertEqual(korean.positions([row('가'),row('가')],'123?4567')[1],'123가4567')
        self.assertEqual(korean.positions([row('가'),row('가')],'123나4567')[1],'123?4567')
        self.assertEqual(korean.positions([row('가'),row('나')],'123?4567')[1],'123?4567')

    def test_split_digits(self):
        def process(rows):
            slots=[dict(ocr='?',choice='?') for _ in range(7)]
            report=dict(slots=slots,geometry={'prefix':2},candidate='판독 보류')
            items=[dict(file=str(i)) for i in range(len(rows))]
            with patch.object(korean,'strip_reads',side_effect=rows):
                korean.refine(report,items,rows)
            return report['candidate']
        reading=('23',[.91,.89])
        votes=[{'v5':reading,'v6':reading},{}]
        self.assertEqual(process([votes]),'판독 보류')
        self.assertEqual(process([votes,votes]),'23?????')
        different=[{'v5':reading,'v6':('21',[.95,.95])},{}]
        self.assertEqual(process([different,different]),'2??????')

if __name__=='__main__':unittest.main()
