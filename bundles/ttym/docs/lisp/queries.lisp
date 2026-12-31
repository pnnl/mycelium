
(defun clean-name-string (str)
  (truncate-string (get-name-string str))
  )

(defun get-uniprot (gene)
  (first
   (loop for product in (get-slot-values gene 'product)
	 append  (loop for dblink in (get-slot-values product 'dblinks)
		       when (fequal (first dblink) 'uniprot)
		       collect (second dblink)
		       )
	 )
   )
  )


(defun print-ewas (filename)
  (tofile filename
	  (format t "st_id,display_name,canonical_gene_name,synonyms_gene_name,uniprot_link,url~%")
	  (loop for gene in (get-class-all-instances '|Genes|)
		for st_id = (get-frame-name gene)
		for display_name = (clean-name-string gene)
		for canonical_gene_name = (get-slot-value gene 'accession-1)
		for synonyms = (get-slot-values gene 'names)
		for uniprot = (get-uniprot gene)
		do (format t "~A,~A,~A,['~{~A~^', '~}'],http://purl.uniprot.org/uniprot/~A,https://biocyc.org/gene?orgid=ECOLI&id=~A~%"
			   st_id
			   display_name
			   canonical_gene_name
			   synonyms
			   uniprot
			   st_id
			   )
		)
	  )
  )


(defun print-complexes (filename)
  (tofile filename
	  (format t "species,st_id,display_name,component_id,component_name,url~%")
	  (loop for cplx in (get-class-all-instances '|Protein-Complexes|)
		do (loop for component in (monomers-of-protein cplx)
			 do (format t "~A,~A,~A,~A,~A,~A~%"
				    "Escherichia coli"
				    (get-frame-name cplx)
				    (truncate-string (clean-name-string cplx))
				    (get-frame-name component)
				    (truncate-string (clean-name-string component))
				    (format nil "https://ecocyc.org/complex?orgid=ECOLI&id=~A"
					    (get-frame-name cplx))
				    )))))


(defun print-reactions (filename)
  (tofile filename
	  (format t "st_id,display_name,pathway_id,pathway_name,input_id,input_name,output_id,output_name,catalyst_id,catalyst_name,url~%")
	  (loop for reaction in (get-class-all-instances '|Reactions|)
		for st_id = (get-frame-name reaction)
		for display_name = (truncate-string (clean-name-string reaction))
		for pathway_id = (get-frame-name (get-slot-value reaction 'in-pathway))
		for pathway_name = (truncate-string (clean-name-string pathway_id))
		for input_id = (mapcar #'get-frame-name (get-slot-values reaction 'left))
		for input_name = (mapcar #'clean-name-string (get-slot-values reaction 'left))
		for output_id = (mapcar #'get-frame-name (get-slot-values reaction 'right))
		for output_name = (mapcar #'clean-name-string (get-slot-values reaction 'right))
		for catalyst_id = (mapcar #'get-frame-name (enzymes-of-reaction reaction))
		for catalyst_name = (mapcar #'clean-name-string (enzymes-of-reaction reaction))
		do (format t "~A,~A,~A,~A,['~{~A~^', '~}'],['~{~A~^', '~}'],['~{~A~^', '~}'],['~{~A~^', '~}'],['~{~A~^', '~}'],['~{~A~^', '~}'],https://biocyc.org/gene?orgid=ECOLI&id=~A~%"
			   st_id
			   display_name
			   pathway_id
			   pathway_name
			   input_id
			   input_name
			   output_id
			   output_name
			   catalyst_id
			   catalyst_name
			   st_id
			   )
		)

	  )

  )


(defun truncate-string (str &optional (max-len 1000))
  "Return STR truncated to at most MAX-LEN characters."
  (subseq (substitute #\Space #\"
		      (substitute #\Space #\Newline
				  (substitute #\Space #\,
					      (substitute #\Space #\' str))))
	  0 (min (length str) max-len)))


(defun print-summary (filename)
  (tofile filename
	  (format t "st_id,display_name,labels,summation,url~%")
	  (loop for pathway in (get-class-all-instances '|Pathways|)
		for st_id = (get-frame-name pathway)
		for display_name = (clean-name-string pathway)
		for labels = (mapcar #'get-frame-name (get-instance-direct-types pathway))
		for summation = (truncate-string (get-slot-value pathway 'comment) 1000)
		for url = (format nil "https://biocyc.org/pathway?orgid=ECOLI&id=~A~%" st_id)
		do (format t "~A,~A,['~{~A~^', '~}'],~A,~A~%"
			   st_id
			   display_name
			   labels
			   summation
			   url
			   )
		)
	  
	  )
  
  )
